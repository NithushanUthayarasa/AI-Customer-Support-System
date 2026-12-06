"""Streamlit view modules for the Customer Support Intelligence Dashboard (Task 4.4D)."""

from src.dashboard.views.classification import render_classification_tab
from src.dashboard.views.overview import render_overview_tab
from src.dashboard.views.rag_analytics import render_rag_analytics_tab
from src.dashboard.views.routing import render_routing_tab
from src.dashboard.views.ticket_submit import format_ticket_result, render_ticket_submit_tab

__all__ = [
    "format_ticket_result",
    "render_classification_tab",
    "render_overview_tab",
    "render_rag_analytics_tab",
    "render_routing_tab",
    "render_ticket_submit_tab",
]
