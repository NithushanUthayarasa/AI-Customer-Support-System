"""Cross-endpoint integration, OpenAPI, retention, and parity tests for Task 4.3F."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import create_app
from src.api.services.audit_logger import AuditEvent, AuditLogger
from src.rag.retriever import TFIDFRetriever


def test_01_openapi_schema_exposes_all_endpoints() -> None:
    """OpenAPI schema generates cleanly and documents all 5 API endpoints."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert {
            "/health",
            "/api/v1/classify",
            "/api/v1/decision",
            "/api/v1/resolve",
            "/api/v1/tickets/process",
            "/api/v1/analytics/summary",
            "/api/v1/analytics/tickets",
        }.issubset(set(schema["paths"].keys()))
        expected_schemas = {
            "HealthResponse",
            "ClassifyRequest",
            "ClassifyResponse",
            "DecisionRequest",
            "DecisionResponse",
            "ResolveRequest",
            "ResolveResponse",
            "TicketProcessRequest",
            "TicketProcessResponse",
            "AnalyticsSummaryResponse",
            "AnalyticsTicketsResponse",
            "ErrorResponse",
        }
        assert expected_schemas.issubset(set(schema["components"]["schemas"].keys()))


def test_02_classification_and_decision_parity_with_ticket_process() -> None:
    """TicketService preserves exact classify & decision values from ml_supporting_summary."""
    payload = {
        "subject": "Duplicate subscription charge",
        "description": "My card was charged twice today for the same subscription renewal.",
    }
    app = create_app()
    with TestClient(app) as client:
        c_res = client.post("/api/v1/classify", json=payload)
        d_res = client.post("/api/v1/decision", json=payload)
        t_res = client.post("/api/v1/tickets/process", json=payload)

        assert c_res.status_code == 200
        assert d_res.status_code == 200
        assert t_res.status_code == 200

        t_body = t_res.json()
        assert t_body["classification"] == c_res.json()
        assert t_body["decision"] == d_res.json()


def test_03_tfidf_default_and_semantic_model_never_loaded() -> None:
    """FastAPI startup uses TFIDFRetriever and never instantiates SentenceTransformer."""
    with patch("src.rag.semantic_retriever.SentenceTransformerEncoder._get_model") as mock_st:
        app = create_app()
        with TestClient(app) as client:
            assert isinstance(app.state.registry.rag_pipeline.retriever, TFIDFRetriever)
            resp = client.post("/api/v1/resolve", json={"query": "password reset link"})
            assert resp.status_code == 200
            mock_st.assert_not_called()


def test_04_audit_logger_retention_limit_and_failure_isolation() -> None:
    """AuditLogger enforces max_history retention and failure paths emit no success event."""
    al = AuditLogger(max_history=3)
    for i in range(5):
        ev = AuditEvent(
            correlation_id=f"corr-{i}",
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
            processing_latency_ms=1.0,
        )
        assert al.record(ev) is True

    retained = al.recent_events
    assert len(retained) == 3
    assert [e.correlation_id for e in retained] == ["corr-2", "corr-3", "corr-4"]

    app = create_app()
    with TestClient(app) as client:
        bad = client.post("/api/v1/tickets/process", json={"description": "   "})
        assert bad.status_code == 422
        assert app.state.audit_logger.recent_events == []
