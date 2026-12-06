"""Tests for Task 4.3B: FastAPI Foundation, ModelRegistry, and Health Endpoint."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import create_app
from src.api.services.model_registry import ModelRegistry
from src.decision.decision_engine import DecisionEngine


def test_01_decision_engine_load_models_and_is_ready() -> None:
    """DecisionEngine starts not ready, becomes ready on load_models(), and is idempotent."""
    engine = DecisionEngine()
    assert engine.is_ready is False

    engine.load_models()
    assert engine.is_ready is True

    # Repeated load_models() must not call joblib.load again
    with patch("src.decision.decision_engine.joblib.load") as mock_load:
        engine.load_models()
        mock_load.assert_not_called()

    # Existing prediction interface remains intact
    ml = engine.predict_ml_signals("Duplicate charge", "My card was charged twice today.")
    assert set(ml.keys()) == {"intent", "sentiment", "priority"}
    assert ml["intent"]["label"] in {"Billing", "Technical", "Account", "Service", "General"}


def test_02_fastapi_startup_and_health_ready() -> None:
    """FastAPI lifespan initializes both ML and TF-IDF RAG; GET /health returns 200 ok."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["app_ready"] is True
        assert body["ml_ready"] is True
        assert body["rag_ready"] is True
        assert body["rag_backend"] == "tfidf"
        assert body["kb_document_count"] == 18
        assert body["version"] == "1.0.0"


def test_03_health_degraded_when_ml_fails_and_sanitized() -> None:
    """If ML startup fails with a sensitive path error, app starts degraded (503) without leaking details."""

    def _failing_ml() -> DecisionEngine:
        raise FileNotFoundError(r"C:\internal\secret\models\intent_model.joblib missing")

    registry = ModelRegistry(decision_engine_factory=_failing_ml)
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["app_ready"] is True
        assert body["ml_ready"] is False
        assert body["rag_ready"] is True
        assert body["kb_document_count"] == 18
        raw = resp.text
        assert "intent_model.joblib" not in raw
        assert "C:\\" not in raw
        assert "Traceback" not in raw


def test_04_health_degraded_when_rag_fails() -> None:
    """If RAG startup fails, ML remains ready and GET /health returns 503 degraded."""

    def _failing_rag():
        raise RuntimeError(r"D:\internal\kb\knowledge_base.jsonl corrupted")

    registry = ModelRegistry(rag_pipeline_factory=_failing_rag)
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["app_ready"] is True
        assert body["ml_ready"] is True
        assert body["rag_ready"] is False
        assert body["kb_document_count"] == 0
        assert "knowledge_base.jsonl" not in resp.text


def test_05_health_degraded_when_both_fail() -> None:
    """If both ML and RAG fail at startup, app starts degraded and returns 503."""
    registry = ModelRegistry(
        decision_engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("ml boom")),
        rag_pipeline_factory=lambda: (_ for _ in ()).throw(RuntimeError("rag boom")),
    )
    app = create_app(registry=registry)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["app_ready"] is True
        assert body["ml_ready"] is False
        assert body["rag_ready"] is False
        assert "boom" not in resp.text


def test_06_registry_repeated_initialize_is_idempotent() -> None:
    """Calling ModelRegistry.initialize() multiple times only invokes factories once."""
    calls = {"ml": 0, "rag": 0}

    def _ml_factory() -> DecisionEngine:
        calls["ml"] += 1
        return DecisionEngine()

    class _FakeRetriever:
        documents = [1, 2, 3]

    class _FakeRAG:
        retriever = _FakeRetriever()

    def _rag_factory():
        calls["rag"] += 1
        return _FakeRAG()

    reg = ModelRegistry(decision_engine_factory=_ml_factory, rag_pipeline_factory=_rag_factory)
    reg.initialize()
    reg.initialize()
    assert calls == {"ml": 1, "rag": 1}
