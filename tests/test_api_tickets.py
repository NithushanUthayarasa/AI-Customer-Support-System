"""Tests for Task 4.3E: POST /api/v1/tickets/process and AuditLogger."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.dependencies import get_ticket_service
from src.api.main import create_app
from src.api.services.audit_logger import AuditEvent, AuditLogger
from src.api.services.model_registry import ModelRegistry


def test_01_successful_end_to_end_processing() -> None:
    """1. Valid ticket runs classification, Decision Engine, and RAG resolution into unified response."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tickets/process",
            headers={"X-Request-ID": "req-e2e-001"},
            json={
                "ticket_id": "TKT-1001",
                "subject": "Password reset link",
                "description": "How long does a password reset link remain valid before expiring?",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ticket_id"] == "TKT-1001"
        assert body["correlation_id"] == "req-e2e-001"
        assert body["processing_latency_ms"] >= 0.0
        assert set(body["classification"].keys()) == {"intent", "sentiment", "priority"}
        assert body["classification"]["sentiment"]["score_type"] == "decision_function_margin"
        assert body["classification"]["priority"]["supporting_only"] is True
        assert "routing_team" in body["decision"]
        assert body["resolution"]["status"] == "ANSWERED"
        assert "KB-ACCT-001" in body["resolution"]["used_document_ids"]


def test_02_billing_duplicate_charge_example() -> None:
    """2. Duplicate charge routes to Finance (High escalation) with KB-BILL-001 grounded answer."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Duplicate subscription charge",
                "description": "My card was charged twice today for the same subscription period.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"]["routing_team"] == "Finance"
        assert body["decision"]["operational_priority"] == "High"
        assert body["decision"]["escalation_required"] is True
        assert body["resolution"]["status"] == "ANSWERED"
        assert "KB-BILL-001" in body["resolution"]["used_document_ids"]


def test_03_critical_technical_outage_example() -> None:
    """3. POS/payment outage triggers Critical Immediate Human Escalation and technical RAG."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "POS terminal down",
                "description": "Our checkout payment terminal stopped processing card payments for all customers.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"]["routing_team"] == "Technical Support"
        assert body["decision"]["operational_priority"] == "Critical"
        assert body["decision"]["escalation_required"] is True
        assert body["decision"]["escalation_level"] == "Immediate Human Escalation"
        assert body["resolution"]["status"] == "ANSWERED"
        assert "KB-TECH-001" in body["resolution"]["used_document_ids"]


def test_04_rag_abstention_still_returns_200() -> None:
    """4. Unsupported query yields RAG ABSTAINED (no citations) within valid 200 response."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Billing ownership",
                "description": "Can I transfer billing ownership of my subscription to another employee?",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["resolution"]["status"] == "ABSTAINED"
        assert body["resolution"]["citations"] == []


def test_05_rag_escalation_still_returns_200() -> None:
    """5. Ambiguous/conflicting query yields RAG ESCALATED (no citations) within valid 200 response."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Delivery address",
                "description": "Can I change the delivery address after the package has shipped?",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["resolution"]["status"] == "ESCALATED"
        assert body["resolution"]["citations"] == []


def test_06_ml_or_rag_unavailable_returns_503() -> None:
    """6-7. /api/v1/tickets/process returns 503 when either ML or RAG fails startup."""
    reg_no_ml = ModelRegistry(
        decision_engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("ml down"))
    )
    with TestClient(create_app(registry=reg_no_ml)) as c_ml:
        r1 = c_ml.post("/api/v1/tickets/process", json={"description": "password reset"})
        assert r1.status_code == 503

    reg_no_rag = ModelRegistry(
        rag_pipeline_factory=lambda: (_ for _ in ()).throw(RuntimeError("rag down"))
    )
    with TestClient(create_app(registry=reg_no_rag)) as c_rag:
        r2 = c_rag.post("/api/v1/tickets/process", json={"description": "password reset"})
        assert r2.status_code == 503


def test_07_invalid_and_whitespace_inputs_return_422() -> None:
    """8. Empty, whitespace-only, missing description, or extra fields return 422."""
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/api/v1/tickets/process", json={"description": ""}).status_code == 422
        assert client.post("/api/v1/tickets/process", json={"description": "   \n\t "}).status_code == 422
        assert client.post("/api/v1/tickets/process", json={"subject": "Only subject"}).status_code == 422
        assert (
            client.post(
                "/api/v1/tickets/process",
                json={"description": "password reset", "extra_field": "nope"},
            ).status_code
            == 422
        )


def test_08_unexpected_internal_error_sanitized() -> None:
    """9. Unexpected exception returns sanitized 500 without leaking paths or tracebacks."""
    mock_service = MagicMock()
    mock_service.process_ticket.side_effect = RuntimeError(r"C:\secret\ticket_crash")
    app = create_app()
    app.dependency_overrides[get_ticket_service] = lambda: mock_service

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/api/v1/tickets/process", json={"description": "password reset"})
        assert resp.status_code == 500
        assert resp.json() == {
            "error": "internal_server_error",
            "detail": "An unexpected error occurred.",
        }
        assert "ticket_crash" not in resp.text
        assert "Traceback" not in resp.text


def test_09_audit_event_created_without_raw_text_or_pii(caplog) -> None:
    """10-11. Audit record is emitted with all required fields and zero raw ticket text or PII."""
    app = create_app()
    raw_subject = "SENSITIVE_SUBJECT_Alice_Wonderland"
    raw_description = "My email is alice@example.com and I forgot my password reset link."

    with caplog.at_level(logging.INFO, logger="api.audit"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/tickets/process",
                headers={"X-Request-ID": "audit-corr-123"},
                json={"subject": raw_subject, "description": raw_description},
            )
            assert resp.status_code == 200
            events = app.state.audit_logger.recent_events
            assert len(events) == 1
            ev = events[0]
            assert isinstance(ev, AuditEvent)
            assert ev.correlation_id == "audit-corr-123"
            assert ev.event_type == "ticket_processed"
            assert ev.processing_outcome == "success"
            body = resp.json()
            assert ev.rag_status == body["resolution"]["status"]
            assert ev.citation_document_ids == body["resolution"]["used_document_ids"]
            assert ev.processing_latency_ms >= 0.0

    serialized = str(ev.to_dict()) + " " + caplog.text
    assert "SENSITIVE_SUBJECT" not in serialized
    assert "Alice_Wonderland" not in serialized
    assert "alice@example.com" not in serialized
    assert raw_description not in serialized


def test_10_audit_logger_failure_handled_safely() -> None:
    """AuditLogger swallows internal logger exceptions safely without crashing."""
    al = AuditLogger(logger_name="api.audit.failing")
    with patch.object(al._logger, "info", side_effect=OSError("disk full")):
        ev = AuditEvent(
            correlation_id="c1",
            timestamp_utc=AuditLogger.utc_now_iso(),
            event_type="ticket_processed",
            endpoint="/api/v1/tickets/process",
            processing_outcome="success",
            intent_label="Account",
            sentiment_label="Neutral",
            priority_label="Medium",
            operational_priority="Medium",
            routing_team="Account Support",
            escalation_required=False,
            escalation_level="Standard Queue",
            needs_review=False,
            rag_status="ANSWERED",
            citation_document_ids=["KB-ACCT-001"],
            processing_latency_ms=2.0,
        )
        assert al.record(ev) is False


def test_11_service_reuse_and_no_per_request_model_reload() -> None:
    """12. Repeated requests reuse initialized models without calling joblib.load."""
    app = create_app()
    with TestClient(app) as client:
        with patch("src.decision.decision_engine.joblib.load") as mock_load:
            r1 = client.post("/api/v1/tickets/process", json={"description": "password reset link"})
            r2 = client.post("/api/v1/tickets/process", json={"description": "duplicate charge"})
            assert r1.status_code == 200
            assert r2.status_code == 200
            mock_load.assert_not_called()
