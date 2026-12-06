"""Tests for Task 4.4C: DashboardAPIClient and Offline/Live Data Loaders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.api_client import (
    DEFAULT_API_BASE_URL,
    DashboardAPIClient,
    DashboardAPIError,
    resolve_api_base_url,
)
from src.dashboard.data_loaders import (
    ALLOWED_TICKET_FIELDS,
    OfflineMetricsError,
    load_classification_metrics,
    load_dashboard_data,
    load_rag_generation_metrics,
    load_rag_retrieval_metrics,
    load_recent_tickets,
    load_summary,
)


def _sample_summary() -> dict:
    return {
        "total_tickets": 2,
        "intent_counts": {"Billing": 1, "Account": 1},
        "sentiment_counts": {"Negative": 1, "Neutral": 1},
        "priority_counts": {"High": 1, "Medium": 1},
        "operational_priority_counts": {"High": 1, "Medium": 1},
        "routing_team_counts": {"Finance": 1, "Account Support": 1},
        "escalation_count": 1,
        "human_review_count": 0,
        "rag_status_counts": {"ANSWERED": 2},
        "citation_document_counts": {"KB-BILL-001": 1, "KB-ACCT-001": 1},
        "average_processing_latency_ms": 3.5,
    }


def _sample_ticket_row() -> dict:
    return {
        "correlation_id": "corr-100",
        "ticket_id": "TKT-100",
        "timestamp_utc": "2026-12-06T10:00:00+00:00",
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
        "processing_latency_ms": 4.2,
    }


def _mock_client(handler) -> DashboardAPIClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return DashboardAPIClient(base_url="http://testserver:8000", client=http_client)


def test_01_configurable_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Base URL resolves from argument, DASHBOARD_API_BASE_URL env var, or local default."""
    monkeypatch.delenv("DASHBOARD_API_BASE_URL", raising=False)
    assert resolve_api_base_url() == DEFAULT_API_BASE_URL

    monkeypatch.setenv("DASHBOARD_API_BASE_URL", "http://localhost:9000/")
    assert resolve_api_base_url() == "http://localhost:9000"
    assert resolve_api_base_url("https://example.local:8443/") == "https://example.local:8443"

    with pytest.raises(ValueError):
        resolve_api_base_url("ftp://invalid-scheme")


def test_02_api_client_success_summary_and_tickets() -> None:
    """API client parses valid summary and tickets responses."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/analytics/summary":
            return httpx.Response(200, json=_sample_summary())
        if request.url.path == "/api/v1/analytics/tickets":
            assert request.url.params["limit"] == "10"
            assert request.url.params["order"] == "asc"
            return httpx.Response(200, json={"count": 1, "tickets": [_sample_ticket_row()]})
        return httpx.Response(404)

    client = _mock_client(_handler)
    summary = client.get_summary()
    assert summary["total_tickets"] == 2

    tickets = client.get_tickets(limit=10, order="asc")
    assert tickets["count"] == 1
    assert tickets["tickets"][0]["correlation_id"] == "corr-100"


def test_03_api_client_invalid_limit_and_order() -> None:
    """Client validates limit (1..500) and order ('desc'|'asc') before making HTTP calls."""
    client = _mock_client(lambda req: httpx.Response(200, json={}))
    for bad_limit in (0, -1, 501, True, "10"):
        with pytest.raises(DashboardAPIError) as exc_info:
            client.get_tickets(limit=bad_limit)  # type: ignore[arg-type]
        assert exc_info.value.error_code == "validation_error"
        assert exc_info.value.status_code == 422

    with pytest.raises(DashboardAPIError) as exc_ord:
        client.get_tickets(order="random")
    assert exc_ord.value.error_code == "validation_error"


def test_04_api_client_error_handling_matrix() -> None:
    """Client maps connection failure, 422, 503, 500, and malformed JSON to sanitized errors."""

    def _conn_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(DashboardAPIError) as e_conn:
        _mock_client(_conn_fail).get_summary()
    assert e_conn.value.error_code == "connection_error"

    def _timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(DashboardAPIError) as e_to:
        _mock_client(_timeout).get_summary()
    assert e_to.value.error_code == "connection_timeout"

    for status, expected_code in [(422, "validation_error"), (503, "service_unavailable"), (500, "unexpected_http_error")]:
        with pytest.raises(DashboardAPIError) as e_http:
            _mock_client(lambda req, s=status: httpx.Response(s, json={"detail": "x"})).get_summary()
        assert e_http.value.error_code == expected_code
        assert e_http.value.status_code == status

    # Malformed non-JSON or missing keys
    with pytest.raises(DashboardAPIError) as e_json:
        _mock_client(lambda req: httpx.Response(200, content=b"not-json")).get_summary()
    assert e_json.value.error_code == "malformed_response"

    with pytest.raises(DashboardAPIError) as e_keys:
        _mock_client(lambda req: httpx.Response(200, json={"unexpected": 1})).get_summary()
    assert e_keys.value.error_code == "malformed_response"


def test_05_data_loaders_live_and_empty_history() -> None:
    """Live loaders normalize summary & tickets cleanly, including empty history."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/analytics/summary":
            s = _sample_summary()
            s["total_tickets"] = 0
            return httpx.Response(200, json=s)
        if request.url.path == "/api/v1/analytics/tickets":
            return httpx.Response(200, json={"count": 0, "tickets": []})
        return httpx.Response(404)

    client = _mock_client(_handler)
    summary = load_summary(client=client)
    assert summary["source"] == "live_api"
    assert summary["total_tickets"] == 0
    assert load_recent_tickets(client=client) == []


def test_06_offline_metrics_loading_from_verified_artifacts() -> None:
    """Offline loaders read verified ML & RAG metrics from disk accurately."""
    cls_m = load_classification_metrics()
    assert cls_m["source"] == "offline_evaluation"
    assert cls_m["intent"]["macro_f1"] == 0.9955
    assert cls_m["sentiment"]["macro_f1"] == 0.8097
    assert cls_m["priority"]["supporting_only"] is True
    assert cls_m["priority"]["accuracy"] == 0.2717

    ret_m = load_rag_retrieval_metrics()
    assert ret_m["source"] == "offline_evaluation"
    assert ret_m["tfidf"]["is_production_default"] is True
    assert ret_m["tfidf"]["recall@1"] == 0.8545
    assert ret_m["semantic"]["is_production_default"] is False
    assert ret_m["semantic"]["recall@5"] == 1.0

    gen_m = load_rag_generation_metrics()
    assert gen_m["source"] == "offline_evaluation"
    assert gen_m["split"] == "test"
    assert gen_m["evidence_held_out"]["test_count"] == 40
    assert gen_m["evidence_held_out"]["accuracy"] == 0.825
    assert gen_m["evidence_held_out"]["false_answer_rate"] == 0.2174
    assert gen_m["evidence_held_out"]["false_abstention_rate"] == 0.1176
    assert gen_m["generation_held_out"]["test_count"] == 36
    assert gen_m["generation_held_out"]["answerable_response_rate"] == 0.8333
    assert gen_m["generation_held_out"]["correct_abstention_rate"] == 0.8889
    assert gen_m["generation_held_out"]["required_fact_coverage"] == 0.8056
    assert gen_m["generation_held_out"]["grounded_response_rate"] == 1.0
    assert gen_m["generation_held_out"]["citation_validity_rate"] == 1.0
    assert gen_m["generation_held_out"]["citation_f1"] == 0.9091


def test_07_offline_metrics_missing_or_malformed_raises_cleanly(tmp_path: Path) -> None:
    """Missing, malformed, or incomplete offline JSON artifacts raise sanitized OfflineMetricsError."""
    with pytest.raises(OfflineMetricsError):
        load_classification_metrics(models_dir=tmp_path)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(OfflineMetricsError):
        load_rag_retrieval_metrics(comparison_path=bad_json)

    # Missing generation JSON
    with pytest.raises(OfflineMetricsError):
        load_rag_generation_metrics(metrics_path=tmp_path / "missing_gen.json")

    # Malformed generation JSON
    with pytest.raises(OfflineMetricsError):
        load_rag_generation_metrics(metrics_path=bad_json)

    # Missing required fields in generation JSON
    incomplete_json = tmp_path / "incomplete_gen.json"
    incomplete_json.write_text(json.dumps({"task": "4.2E", "split": "test"}), encoding="utf-8")
    with pytest.raises(OfflineMetricsError):
        load_rag_generation_metrics(metrics_path=incomplete_json)

    # Non-dependence on Markdown: passing a valid custom JSON works without any .md file nearby
    custom_json = tmp_path / "custom_gen.json"
    custom_json.write_text(
        json.dumps(
            {
                "split": "test",
                "sample_count": 10,
                "metrics": {
                    "answerable_response_rate": 0.9,
                    "correct_abstention_rate": 0.8,
                    "required_fact_coverage": 0.7,
                    "grounded_response_rate": 1.0,
                    "citation_validity_rate": 1.0,
                    "citation_f1": 0.9,
                },
                "evidence_held_out": {
                    "test_count": 10,
                    "accuracy": 0.8,
                    "false_answer_rate": 0.1,
                    "false_abstention_rate": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_rag_generation_metrics(metrics_path=custom_json)
    assert loaded["generation_held_out"]["answerable_response_rate"] == 0.9


def test_08_privacy_and_unified_bundle_contract() -> None:
    """Dashboard data contract strips any forbidden PII fields and preserves expected keys."""
    leaky_row = _sample_ticket_row()
    leaky_row["subject"] = "SECRET_SUBJECT"
    leaky_row["description"] = "SECRET_DESCRIPTION"
    leaky_row["customer_name"] = "Alice"
    leaky_row["customer_email"] = "alice@example.com"
    leaky_row["raw_query"] = "SECRET_QUERY"

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/analytics/summary":
            return httpx.Response(200, json=_sample_summary())
        if request.url.path == "/api/v1/analytics/tickets":
            return httpx.Response(200, json={"count": 1, "tickets": [leaky_row]})
        return httpx.Response(404)

    bundle = load_dashboard_data(limit=25, client=_mock_client(_handler))
    assert set(bundle.keys()) == {
        "summary",
        "recent_tickets",
        "classification_metrics",
        "rag_retrieval_metrics",
        "rag_generation_metrics",
    }
    row = bundle["recent_tickets"][0]
    assert set(row.keys()) == set(ALLOWED_TICKET_FIELDS)
    dumped = json.dumps(bundle["recent_tickets"])
    for forbidden in ("SECRET_SUBJECT", "SECRET_DESCRIPTION", "alice@example.com", "SECRET_QUERY"):
        assert forbidden not in dumped
