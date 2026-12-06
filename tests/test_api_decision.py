"""Tests for Task 4.3C: POST /api/v1/decision."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.dependencies import get_decision_service
from src.api.main import create_app
from src.api.services.model_registry import ModelRegistry

EXPECTED_DECISION_KEYS = {
    "operational_priority",
    "routing_team",
    "escalation_required",
    "escalation_level",
    "needs_review",
    "escalation_reason_type",
    "secondary_intents",
    "recommended_action",
    "decision_reason",
    "decision_source",
    "ml_supporting_summary",
}


def test_01_billing_duplicate_charge_routing() -> None:
    """Duplicate charge triggers Finance routing and High escalation."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/decision",
            json={
                "subject": "Charged twice for subscription",
                "description": "My card was charged twice today for the same subscription renewal.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == EXPECTED_DECISION_KEYS
        assert body["routing_team"] == "Finance"
        assert body["operational_priority"] == "High"
        assert body["escalation_required"] is True
        assert body["escalation_level"] == "Human Review"


def test_02_critical_pos_outage_escalation() -> None:
    """POS / payment-processing outage triggers Critical Immediate Human Escalation."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/decision",
            json={
                "subject": "POS terminal down",
                "description": "Our checkout payment terminal stopped processing card payments for all customers.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["routing_team"] == "Technical Support"
        assert body["operational_priority"] == "Critical"
        assert body["escalation_required"] is True
        assert body["escalation_level"] == "Immediate Human Escalation"


def test_03_normal_account_support_routing() -> None:
    """Standard account password/access inquiry routes to Account Support without escalation."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/decision",
            json={
                "subject": "Account access",
                "description": "I forgot my password and need a reset link.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == EXPECTED_DECISION_KEYS
        assert body["routing_team"] == "Account Support"
        assert body["operational_priority"] == "Medium"
        assert body["escalation_required"] is False


def test_04_invalid_request_validation() -> None:
    """Missing, empty, or whitespace description returns 422."""
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/api/v1/decision", json={"subject": "No desc"}).status_code == 422
        assert client.post("/api/v1/decision", json={"description": ""}).status_code == 422
        assert client.post("/api/v1/decision", json={"description": "   \n "}).status_code == 422


def test_05_reject_unexpected_ml_predictions_input() -> None:
    """Client-supplied ml_predictions must be rejected (422) so trusted models cannot be spoofed."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/decision",
            json={
                "subject": "POS outage",
                "description": "Checkout terminals are down.",
                "ml_predictions": {"intent": {"label": "General", "confidence": 0.99}},
            },
        )
        assert resp.status_code == 422


def test_06_ml_unavailable_returns_503() -> None:
    """When ML subsystem is unavailable, /api/v1/decision returns 503."""
    registry = ModelRegistry(
        decision_engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("ml unavailable"))
    )
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/decision",
            json={"description": "Need help with billing invoice."},
        )
        assert resp.status_code == 503
        assert resp.json()["error"] == "service_unavailable"


def test_07_unexpected_internal_error_sanitized() -> None:
    """Unexpected exception in DecisionService returns sanitized 500."""
    mock_service = MagicMock()
    mock_service.decide.side_effect = RuntimeError(r"C:\secret\decision_crash")
    app = create_app()
    app.dependency_overrides[get_decision_service] = lambda: mock_service

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/api/v1/decision",
            json={"description": "Need help with my order."},
        )
        assert resp.status_code == 500
        assert resp.json() == {
            "error": "internal_server_error",
            "detail": "An unexpected error occurred.",
        }
        assert "decision_crash" not in resp.text
