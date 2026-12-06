"""Tab 1: Overview — Live API summary metrics, distributions, and recent PII-free tickets."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import streamlit as st

from src.dashboard.data_loaders import (
    ALLOWED_TICKET_FIELDS,
    CANONICAL_INTENTS,
    CANONICAL_PRIORITIES,
    CANONICAL_ROUTING_TEAMS,
    CANONICAL_SENTIMENTS,
    reindex_category_counts,
)


def _dict_to_chart_df(
    counts: dict[str, int] | None,
    label_col: str,
    canonical: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    normalized = reindex_category_counts(counts, canonical) if canonical is not None else dict(sorted((counts or {}).items()))
    if not normalized:
        return pd.DataFrame(columns=[label_col, "count"])
    return pd.DataFrame(
        [{"label": k, "count": v} for k, v in normalized.items()]
    ).rename(columns={"label": label_col})


def sanitize_recent_tickets_for_display(tickets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project ticket records strictly onto PII-free ALLOWED_TICKET_FIELDS."""
    rows: list[dict[str, Any]] = []
    for item in tickets:
        if not isinstance(item, dict):
            continue
        clean = {k: item.get(k) for k in ALLOWED_TICKET_FIELDS}
        clean["citation_document_ids"] = ", ".join(clean.get("citation_document_ids") or [])
        rows.append(clean)
    return rows


def render_overview_tab(
    summary: dict[str, Any] | None,
    api_error_msg: str | None,
    tickets_fetcher: Callable[[int], list[dict[str, Any]]],
) -> None:
    """Render Live API Overview KPIs, distributions, and Recent Tickets."""
    st.subheader("Live Runtime Overview")
    st.caption("Source: Live FastAPI Telemetry (`GET /api/v1/analytics/summary` & `/tickets`)")

    if summary is None:
        st.warning(api_error_msg or "Live analytics are currently unavailable.")
        return

    rag_counts = summary.get("rag_status_counts", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Processed Tickets", summary["total_tickets"])
    c2.metric("Escalations", summary["escalation_count"])
    c3.metric("Human Review Required", summary["human_review_count"])
    c4.metric("Avg Latency (ms)", f"{summary['average_processing_latency_ms']:.2f}")

    r1, r2, r3 = st.columns(3)
    r1.metric("RAG ANSWERED", rag_counts.get("ANSWERED", 0))
    r2.metric("RAG ABSTAINED", rag_counts.get("ABSTAINED", 0))
    r3.metric("RAG ESCALATED", rag_counts.get("ESCALATED", 0))

    st.divider()
    st.markdown("#### Live Distributions")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Intent Distribution**")
        df_int = _dict_to_chart_df(summary.get("intent_counts", {}), "Intent", CANONICAL_INTENTS)
        if not df_int.empty:
            st.bar_chart(df_int.set_index("Intent"))
        else:
            st.info("No live intent data yet.")

        st.markdown("**Priority Distribution (ML Supporting Signal)**")
        df_prio = _dict_to_chart_df(summary.get("priority_counts", {}), "Priority", CANONICAL_PRIORITIES)
        if not df_prio.empty:
            st.bar_chart(df_prio.set_index("Priority"))
        else:
            st.info("No live priority data yet.")

    with col_b:
        st.markdown("**Sentiment Distribution**")
        df_sent = _dict_to_chart_df(summary.get("sentiment_counts", {}), "Sentiment", CANONICAL_SENTIMENTS)
        if not df_sent.empty:
            st.bar_chart(df_sent.set_index("Sentiment"))
        else:
            st.info("No live sentiment data yet.")

        st.markdown("**Routing Team Distribution**")
        df_team = _dict_to_chart_df(summary.get("routing_team_counts", {}), "Routing Team", CANONICAL_ROUTING_TEAMS)
        if not df_team.empty:
            st.bar_chart(df_team.set_index("Routing Team"))
        else:
            st.info("No live routing data yet.")

    st.divider()
    st.markdown("#### Recent Processed Tickets (PII-Free)")
    limit = st.selectbox("Show recent tickets", options=[10, 25, 50, 100], index=1, key="overview_limit")
    try:
        recent = tickets_fetcher(int(limit))
        display_rows = sanitize_recent_tickets_for_display(recent)
        if display_rows:
            st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No processed tickets recorded yet. Submit a ticket in the Ticket Processing tab.")
    except Exception:
        st.warning("Unable to load recent tickets from the backend API.")
