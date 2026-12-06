"""Tests for Task 4.3C: POST /api/v1/classify."""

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


def test_01_valid_classification_and_structure() -> None:
    """Valid request returns Intent, Sentiment (margin), and Priority (supporting-only)."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/classify",
            json={
                "subject": "Password reset help",
                "description": "I forgot my password and cannot sign in to my account.",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {"intent", "sentiment", "priority"}

        assert body["intent"]["label"] in {"Billing", "Technical", "Account", "Service", "General"}
        assert 0.0 <= body["intent"]["confidence"] <= 1.0

        assert body["sentiment"]["label"] in {"Positive", "Neutral", "Negative"}
        assert isinstance(body["sentiment"]["score"], float)
        assert body["sentiment"]["score_type"] == "decision_function_margin"

        assert body["priority"]["label"] in {"Low", "Medium", "High", "Critical"}
        assert 0.0 <= body["priority"]["confidence"] <= 1.0
        assert body["priority"]["supporting_only"] is True


def test_02_empty_and_whitespace_descriptions_return_422() -> None:
    """Empty and whitespace-only descriptions fail validation with 422."""
    app = create_app()
    with TestClient(app) as client:
        for bad_desc in ("", "   \t\n "):
            resp = client.post(
                "/api/v1/classify",
                json={"subject": "Test", "description": bad_desc},
            )
            assert resp.status_code == 422


def test_03_missing_required_description_returns_422() -> None:
    """Missing description field returns 422."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/api/v1/classify", json={"subject": "Only subject"})
        assert resp.status_code == 422


def test_04_ml_unavailable_returns_503() -> None:
    """When ML startup fails, /api/v1/classify returns sanitized 503."""
    registry = ModelRegistry(
        decision_engine_factory=lambda: (_ for _ in ()).throw(RuntimeError(r"C:\secret\model.joblib"))
    )
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/classify",
            json={"description": "My invoice has a duplicate charge."},
        )
        assert resp.status_code == 503
        assert resp.json()["error"] == "service_unavailable"
        assert "model.joblib" not in resp.text


def test_05_unexpected_model_error_returns_sanitized_500() -> None:
    """Unexpected runtime errors return sanitized 500 without paths or tracebacks."""
    mock_service = MagicMock()
    mock_service.classify.side_effect = RuntimeError(r"D:\internal\secret_vectorizer_crash")
    app = create_app()
    app.dependency_overrides[get_decision_service] = lambda: mock_service

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/api/v1/classify",
            json={"description": "Cannot open my account."},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body == {
            "error": "internal_server_error",
            "detail": "An unexpected error occurred.",
        }
        assert "secret_vectorizer_crash" not in resp.text
        assert "Traceback" not in resp.text
