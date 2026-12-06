"""Streamlit Dashboard UI for the AI Customer Support Intelligence System (Task 4.4D).

Run locally with:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dashboard.api_client import DashboardAPIClient, DashboardAPIError
from src.dashboard.data_loaders import (
    OfflineMetricsError,
    load_classification_metrics,
    load_rag_generation_metrics,
    load_rag_retrieval_metrics,
    load_recent_tickets,
    load_summary,
)
from src.dashboard.views import (
    render_classification_tab,
    render_overview_tab,
    render_rag_analytics_tab,
    render_routing_tab,
    render_ticket_submit_tab,
)


def main() -> None:
    st.set_page_config(
        page_title="AI Customer Support Intelligence Dashboard",
        layout="wide",
    )
    st.title("AI Customer Support Intelligence Dashboard")

    client = DashboardAPIClient()

    with st.sidebar:
        st.header("Backend Connection")
        st.caption(f"API Base URL: `{client.base_url}`")
        if st.button("Refresh Data"):
            st.rerun()

    # 1. Check FastAPI /health independently from analytics
    health_data = None
    health_error: str | None = None
    try:
        health_data = client.get_health()
    except DashboardAPIError as exc:
        if exc.error_code in {"connection_error", "connection_timeout"}:
            health_error = f"API unavailable: {exc.message}"
        elif exc.error_code == "service_unavailable":
            health_error = "API degraded (503): One or more backend subsystems are not ready."
        else:
            health_error = f"API health check failed: {exc.message}"

    # 2. Load live analytics summary + recent tickets safely
    summary = None
    recent_tickets = None
    analytics_error: str | None = None
    try:
        summary = load_summary(client=client)
        recent_tickets = load_recent_tickets(limit=50, client=client)
    except DashboardAPIError as exc:
        if exc.error_code in {"connection_error", "connection_timeout"}:
            analytics_error = f"API unavailable: {exc.message}"
        elif exc.error_code == "service_unavailable":
            analytics_error = "Analytics unavailable (503): Ticket history store is not ready."
        else:
            analytics_error = f"Analytics unavailable: {exc.message}"

    # 3. Load offline evaluation metrics independently (works even when FastAPI is down)
    cls_metrics = None
    ret_metrics = None
    gen_metrics = None
    offline_error: str | None = None
    try:
        cls_metrics = load_classification_metrics()
        ret_metrics = load_rag_retrieval_metrics()
        gen_metrics = load_rag_generation_metrics()
    except OfflineMetricsError as exc:
        offline_error = f"Offline evaluation artifact unavailable: {exc}"

    # Top KPI / Status Strip
    k1, k2, k3, k4 = st.columns(4)
    if health_data is not None and health_data.get("status") == "ok":
        k1.metric("API Status", "Online (OK)")
    elif health_data is not None:
        k1.metric("API Status", "Degraded (503)")
    else:
        k1.metric("API Status", "Unavailable")

    if summary is not None:
        k2.metric("Total Tickets", summary["total_tickets"])
        k3.metric("Escalations", summary["escalation_count"])
        k4.metric("Avg Latency", f"{summary['average_processing_latency_ms']:.2f} ms")
    else:
        k2.metric("Total Tickets", "N/A")
        k3.metric("Escalations", "N/A")
        k4.metric("Avg Latency", "N/A")

    if health_error:
        st.error(health_error)
    if analytics_error and analytics_error != health_error:
        st.warning(analytics_error)
    if offline_error:
        st.warning(offline_error)

    tabs = st.tabs(
        [
            "Overview",
            "Classification Analytics",
            "Routing & Escalation",
            "RAG Analytics",
            "Ticket Processing",
        ]
    )

    with tabs[0]:
        render_overview_tab(
            summary=summary,
            api_error_msg=analytics_error,
            tickets_fetcher=lambda lim: load_recent_tickets(limit=lim, client=client),
        )
    with tabs[1]:
        render_classification_tab(
            classification_metrics=cls_metrics,
            offline_error_msg=offline_error,
            summary=summary,
        )
    with tabs[2]:
        render_routing_tab(
            summary=summary,
            recent_tickets=recent_tickets,
            api_error_msg=analytics_error,
        )
    with tabs[3]:
        render_rag_analytics_tab(
            retrieval_metrics=ret_metrics,
            generation_metrics=gen_metrics,
            offline_error_msg=offline_error,
            summary=summary,
        )
    with tabs[4]:
        render_ticket_submit_tab(client=client)


if __name__ == "__main__":
    main()
