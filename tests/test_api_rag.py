"""Tests for Task 4.3D: POST /api/v1/resolve."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.dependencies import get_rag_service
from src.api.main import create_app
from src.api.services.model_registry import ModelRegistry
from src.rag.pipeline import RAGPipeline

EXPECTED_RAG_RESULT_KEYS = {
    "query",
    "normalized_query",
    "retrieved_documents",
    "evidence_decision",
    "status",
    "response",
    "citations",
    "used_document_ids",
    "grounding_confidence",
    "supported_claims",
    "unsupported_claims",
    "abstention_reason",
    "latency_ms",
}


def test_01_answerable_query_returns_answered_with_citations() -> None:
    """1 & 10. Real local RAGPipeline returns ANSWERED with verifiable citations and exact fields."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/resolve",
            json={"query": "How long does a password reset link remain valid?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == EXPECTED_RAG_RESULT_KEYS
        assert body["status"] == "ANSWERED"
        assert body["evidence_decision"] == "ANSWER"
        assert "KB-ACCT-001" in body["used_document_ids"]
        assert len(body["citations"]) >= 1
        assert body["citations"][0]["document_id"] == "KB-ACCT-001"
        assert body["citations"][0]["source"] == "internal_support_kb"
        assert body["unsupported_claims"] == []
        assert body["abstention_reason"] is None


def test_02_unsupported_query_returns_abstained_with_no_citations() -> None:
    """2. Unsupported in-domain query returns 200 ABSTAINED with empty citations."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/resolve",
            json={"query": "Can I transfer billing ownership of my subscription to another employee?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ABSTAINED"
        assert body["evidence_decision"] == "ABSTAIN"
        assert body["citations"] == []
        assert body["used_document_ids"] == []
        assert body["abstention_reason"] is not None


def test_03_escalation_query_returns_escalated_with_no_citations() -> None:
    """3. Conflicting/ambiguous query returns 200 ESCALATED with empty citations."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/resolve",
            json={"query": "Can I change the delivery address after the package has shipped?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ESCALATED"
        assert body["evidence_decision"] == "ESCALATE"
        assert body["citations"] == []
        assert body["used_document_ids"] == []
        assert body["abstention_reason"] == "ambiguous_or_conflicting_evidence"


def test_04_empty_whitespace_long_and_extra_fields_return_422() -> None:
    """4-7. Empty, whitespace-only, >2000 char queries, and extra fields return 422."""
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/api/v1/resolve", json={"query": ""}).status_code == 422
        assert client.post("/api/v1/resolve", json={"query": "   \t\n  "}).status_code == 422
        assert client.post("/api/v1/resolve", json={"query": "a" * 2001}).status_code == 422
        assert (
            client.post(
                "/api/v1/resolve",
                json={"query": "password reset", "retrieval_backend": "semantic"},
            ).status_code
            == 422
        )


def test_05_rag_unavailable_returns_503() -> None:
    """8. When RAG subsystem fails startup, /api/v1/resolve returns sanitized 503."""
    registry = ModelRegistry(
        rag_pipeline_factory=lambda: (_ for _ in ()).throw(RuntimeError(r"D:\secret\kb.jsonl"))
    )
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.post("/api/v1/resolve", json={"query": "password reset"})
        assert resp.status_code == 503
        assert resp.json()["error"] == "service_unavailable"
        assert "kb.jsonl" not in resp.text


def test_06_unexpected_internal_error_returns_sanitized_500() -> None:
    """9. Unexpected exception in RAGService returns sanitized 500."""
    mock_service = MagicMock()
    mock_service.resolve.side_effect = RuntimeError(r"C:\secret\rag_crash_path")
    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: mock_service

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/api/v1/resolve", json={"query": "password reset"})
        assert resp.status_code == 500
        assert resp.json() == {
            "error": "internal_server_error",
            "detail": "An unexpected error occurred.",
        }
        assert "rag_crash_path" not in resp.text
        assert "Traceback" not in resp.text


def test_07_response_matches_direct_rag_pipeline_result() -> None:
    """10. API response matches RAGPipeline.resolve() output (apart from latency_ms)."""
    q = "How many months of past itemized invoices can I download?"
    direct = RAGPipeline().resolve(q).to_dict()

    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/api/v1/resolve", json={"query": q})
        assert resp.status_code == 200
        api_body = resp.json()

    direct.pop("latency_ms")
    api_body.pop("latency_ms")
    assert api_body == direct
