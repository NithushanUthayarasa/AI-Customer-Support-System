"""HTTP client for communicating with the FastAPI Customer Support backend (Task 4.4C)."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_BASE_URL_ENV_VAR = "DASHBOARD_API_BASE_URL"


class DashboardAPIError(RuntimeError):
    """Sanitized, UI-safe error raised when FastAPI communication fails."""

    def __init__(
        self,
        error_code: str,
        message: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


def resolve_api_base_url(base_url: str | None = None) -> str:
    """Resolve FastAPI base URL from explicit argument, env var, or local default."""
    raw = (base_url if base_url is not None else os.environ.get(API_BASE_URL_ENV_VAR, "")) or DEFAULT_API_BASE_URL
    cleaned = raw.strip().rstrip("/")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError("API base URL must start with http:// or https://.")
    return cleaned


class DashboardAPIClient:
    """Synchronous httpx client for FastAPI analytics, health, and ticket endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = 10.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = resolve_api_base_url(base_url)
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def _request_json(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            if self._external_client is not None:
                resp = self._external_client.request(
                    method,
                    f"{self.base_url}{path}",
                    params=params,
                    json=json_body,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.request(
                        method,
                        f"{self.base_url}{path}",
                        params=params,
                        json=json_body,
                    )
        except httpx.TimeoutException as exc:
            raise DashboardAPIError(
                error_code="connection_timeout",
                message="Backend API request timed out. Please verify the FastAPI server is running.",
            ) from exc
        except httpx.RequestError as exc:
            raise DashboardAPIError(
                error_code="connection_error",
                message="Unable to connect to the backend API. Please verify the FastAPI server is running.",
            ) from exc

        if resp.status_code == 422:
            raise DashboardAPIError(
                error_code="validation_error",
                message="The request parameters or payload failed backend validation.",
                status_code=422,
            )
        if resp.status_code == 503:
            raise DashboardAPIError(
                error_code="service_unavailable",
                message="Backend service or analytics store is currently unavailable.",
                status_code=503,
            )
        if resp.status_code != 200:
            raise DashboardAPIError(
                error_code="unexpected_http_error",
                message=f"Backend API returned unexpected status {resp.status_code}.",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Backend API returned invalid JSON.",
                status_code=resp.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Backend API returned an unexpected response structure.",
                status_code=resp.status_code,
            )
        return data

    def get_health(self) -> dict[str, Any]:
        """Fetch backend readiness from GET /health."""
        data = self._request_json("GET", "/health")
        required = {"status", "app_ready", "ml_ready", "rag_ready", "rag_backend", "kb_document_count"}
        if not required.issubset(data.keys()):
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Health response is missing required fields.",
                status_code=200,
            )
        return data

    def get_summary(self) -> dict[str, Any]:
        """Fetch aggregate PII-free ticket analytics from GET /api/v1/analytics/summary."""
        data = self._request_json("GET", "/api/v1/analytics/summary")
        required = {
            "total_tickets",
            "intent_counts",
            "sentiment_counts",
            "priority_counts",
            "operational_priority_counts",
            "routing_team_counts",
            "escalation_count",
            "human_review_count",
            "rag_status_counts",
            "citation_document_counts",
            "average_processing_latency_ms",
        }
        if not required.issubset(data.keys()):
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Analytics summary response is missing required fields.",
                status_code=200,
            )
        return data

    def get_tickets(self, limit: int = 50, order: str = "desc") -> dict[str, Any]:
        """Fetch recent PII-free ticket records from GET /api/v1/analytics/tickets."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 500:
            raise DashboardAPIError(
                error_code="validation_error",
                message="limit must be an integer between 1 and 500.",
                status_code=422,
            )
        if order not in {"desc", "asc"}:
            raise DashboardAPIError(
                error_code="validation_error",
                message="order must be 'desc' or 'asc'.",
                status_code=422,
            )

        data = self._request_json(
            "GET",
            "/api/v1/analytics/tickets",
            params={"limit": limit, "order": order},
        )
        if "count" not in data or "tickets" not in data or not isinstance(data["tickets"], list):
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Analytics tickets response is missing required fields.",
                status_code=200,
            )
        return data

    def process_ticket(
        self,
        subject: str,
        description: str,
        ticket_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit a ticket to POST /api/v1/tickets/process."""
        if not isinstance(description, str) or not description.strip():
            raise DashboardAPIError(
                error_code="validation_error",
                message="Ticket description must not be empty.",
                status_code=422,
            )
        payload: dict[str, Any] = {
            "subject": subject,
            "description": description,
        }
        if ticket_id is not None:
            payload["ticket_id"] = ticket_id
        data = self._request_json("POST", "/api/v1/tickets/process", json_body=payload)
        required = {"correlation_id", "classification", "decision", "resolution", "processing_latency_ms"}
        if not required.issubset(data.keys()):
            raise DashboardAPIError(
                error_code="malformed_response",
                message="Ticket processing response is missing required fields.",
                status_code=200,
            )
        return data
