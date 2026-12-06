"""Dashboard data-access package (Task 4.4C)."""

from src.dashboard.api_client import (
    API_BASE_URL_ENV_VAR,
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

__all__ = [
    "ALLOWED_TICKET_FIELDS",
    "API_BASE_URL_ENV_VAR",
    "DEFAULT_API_BASE_URL",
    "DashboardAPIClient",
    "DashboardAPIError",
    "OfflineMetricsError",
    "load_classification_metrics",
    "load_dashboard_data",
    "load_rag_generation_metrics",
    "load_rag_retrieval_metrics",
    "load_recent_tickets",
    "load_summary",
    "resolve_api_base_url",
]
