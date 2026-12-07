"""Final pre-submission assessment verification scenarios (Cases 01-11)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import create_app
from src.api.services.model_registry import ModelRegistry, ServiceNotReadyError


def test_final_assessment_cases_01_to_10(tmp_path: Path) -> None:
    """Execute Cases 01-10 end-to-end against the real FastAPI + ML + Decision + RAG stack."""
    app = create_app(history_db_path=tmp_path / "final_cases.db")
    with TestClient(app) as client:
        # CASE 01 — Duplicate subscription charge
        c1 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Duplicate subscription charge",
                "description": "I was charged twice for my monthly subscription, and nobody has responded to my complaint for three days.",
            },
        )
        assert c1.status_code == 200
        b1 = c1.json()
        assert b1["decision"]["routing_team"] == "Finance"
        assert b1["decision"]["operational_priority"] == "High"
        assert b1["decision"]["escalation_required"] is True
        assert b1["decision"]["escalation_reason_type"] == "BUSINESS_ESCALATION"
        assert b1["resolution"]["status"] == "ANSWERED"
        assert "KB-BILL-001" in b1["resolution"]["used_document_ids"]

        # CASE 02 — POS outage
        c2 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "POS outage",
                "description": "Our POS system is completely down and we cannot process any customer payments.",
            },
        )
        assert c2.status_code == 200
        b2 = c2.json()
        assert b2["classification"]["intent"]["label"] == "Technical"
        assert b2["classification"]["sentiment"]["label"] == "Negative"
        assert b2["decision"]["routing_team"] == "Technical Support"
        assert b2["decision"]["operational_priority"] == "Critical"
        assert b2["decision"]["escalation_required"] is True
        assert b2["decision"]["escalation_level"] == "Immediate Human Escalation"
        assert b2["decision"]["escalation_reason_type"] == "BUSINESS_ESCALATION"

        # CASE 03 — Password reset
        c3 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Password reset",
                "description": "I forgot my password and cannot log into my account.",
            },
        )
        assert c3.status_code == 200
        b3 = c3.json()
        assert b3["classification"]["intent"]["label"] == "Account"
        assert b3["decision"]["routing_team"] == "Account Support"
        assert b3["decision"]["escalation_required"] is False
        assert b3["resolution"]["status"] == "ANSWERED"
        assert "KB-ACCT-001" in b3["resolution"]["used_document_ids"]

        # CASE 04 — Normal technical issue
        c4 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Application crash",
                "description": "The application crashes with an error code every time I open settings.",
            },
        )
        assert c4.status_code == 200
        b4 = c4.json()
        assert b4["decision"]["routing_team"] == "Technical Support"
        assert b4["decision"]["operational_priority"] == "Medium"
        assert b4["decision"]["escalation_required"] is False

        # CASE 05 — Account access
        c5 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Sign-in problem",
                "description": "I can't sign in to my account.",
            },
        )
        assert c5.status_code == 200
        b5 = c5.json()
        assert b5["classification"]["intent"]["label"] in {"Account", "Technical"}
        assert b5["decision"]["escalation_required"] is False

        # CASE 06 — Unsupported RAG
        c6 = client.post(
            "/api/v1/resolve",
            json={"query": "Can you arrange commercial shipping from Earth to Mars?"},
        )
        assert c6.status_code == 200
        b6 = c6.json()
        assert b6["status"] == "ABSTAINED"
        assert b6["citations"] == []
        assert b6["used_document_ids"] == []

        # CASE 07 — Ambiguous query
        c7 = client.post(
            "/api/v1/resolve",
            json={"query": "I cancelled my enterprise hardware warranty and also need help with the related billing."},
        )
        assert c7.status_code == 200
        b7 = c7.json()
        assert b7["status"] == "ESCALATED"
        assert b7["citations"] == []

        # CASE 08 — Multiple complaints
        c8 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Login and billing",
                "description": "I cannot sign in to my account and I was charged twice for my subscription.",
            },
        )
        assert c8.status_code == 200
        b8 = c8.json()
        assert b8["decision"]["routing_team"] == "Finance"
        assert b8["decision"]["operational_priority"] == "High"
        assert "Account" in b8["decision"]["secondary_intents"]

        # CASE 09 — Spelling / noisy input
        c9 = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "help",
                "description": "my passwrd reset linkk isnt workngg help pls",
            },
        )
        assert c9.status_code == 200
        b9 = c9.json()
        assert b9["classification"]["intent"]["label"] in {"Account", "Technical", "Billing", "Service", "General"}

        # CASE 10 — Malformed API requests (whitespace-only & disallowed extra field)
        c10_blank = client.post("/api/v1/tickets/process", json={"subject": "", "description": "   "})
        assert c10_blank.status_code == 422
        c10_extra = client.post(
            "/api/v1/decision",
            json={"description": "hello", "ml_predictions": {"intent": {"label": "Billing"}}},
        )
        assert c10_extra.status_code == 422


def test_final_assessment_case_11_rag_service_unavailable(tmp_path: Path) -> None:
    """CASE 11 — Unavailable RAG subsystem returns sanitized 503 without traceback leakage."""
    reg = ModelRegistry(
        rag_pipeline_factory=lambda: (_ for _ in ()).throw(RuntimeError(r"D:\internal\secret_kb.jsonl"))
    )

    app = create_app(registry=reg, history_db_path=tmp_path / "fail_rag.db")
    with TestClient(app) as client:
        resp = client.post("/api/v1/resolve", json={"query": "How do I reset my password?"})
        assert resp.status_code == 503
        body = resp.json()
        assert body["error"] == "service_unavailable"
        assert "secret_kb.jsonl" not in resp.text
        assert "Traceback" not in resp.text
