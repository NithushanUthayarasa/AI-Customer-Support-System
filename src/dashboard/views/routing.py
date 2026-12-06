"""Tab 3: Routing & Escalation — Live Decision Engine routing and escalation visibility."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.data_loaders import (
    CANONICAL_ESCALATION_REASON_TYPES,
    CANONICAL_OPERATIONAL_PRIORITIES,
    CANONICAL_ROUTING_TEAMS,
    ESCALATION_REASON_DISPLAY_LABELS,
    reindex_category_counts,
)

ROUTING_MAPPING_REFERENCE = [
    {"Domain / Effective Intent": "Billing", "Assigned Routing Team": "Finance"},
    {"Domain / Effective Intent": "Technical", "Assigned Routing Team": "Technical Support"},
    {"Domain / Effective Intent": "Account", "Assigned Routing Team": "Account Support"},
    {"Domain / Effective Intent": "Service", "Assigned Routing Team": "Service Operations"},
    {"Domain / Effective Intent": "General", "Assigned Routing Team": "Customer Support"},
]


def build_routing_chart_dfs(summary: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Build canonical-ordered routing and operational priority DataFrames preserving zero counts."""
    rt_counts = reindex_category_counts(summary.get("routing_team_counts"), CANONICAL_ROUTING_TEAMS)
    op_counts = reindex_category_counts(
        summary.get("operational_priority_counts"), CANONICAL_OPERATIONAL_PRIORITIES
    )
    return {
        "routing_team": pd.DataFrame(list(rt_counts.items()), columns=["Team", "Count"]),
        "operational_priority": pd.DataFrame(list(op_counts.items()), columns=["Operational Priority", "Count"]),
    }


def build_escalation_breakdown_df(summary: dict[str, Any]) -> pd.DataFrame:
    """Build canonical-ordered escalation reason breakdown with clear human-readable labels."""
    counts = reindex_category_counts(
        summary.get("escalation_reason_counts"), CANONICAL_ESCALATION_REASON_TYPES
    )
    rows = [
        {
            "Escalation Reason": ESCALATION_REASON_DISPLAY_LABELS.get(k, k),
            "Reason Code": k,
            "Count": v,
        }
        for k, v in counts.items()
    ]
    return pd.DataFrame(rows)


def render_routing_tab(
    summary: dict[str, Any] | None,
    recent_tickets: list[dict[str, Any]] | None,
    api_error_msg: str | None,
) -> None:
    """Render live routing-team, operational-priority, and escalation telemetry."""
    st.subheader("Routing & Escalation")
    st.caption("Source: Live Decision Engine Telemetry (`GET /api/v1/analytics/summary` & `/tickets`)")

    if summary is None:
        st.warning(api_error_msg or "Routing telemetry is currently unavailable.")
    else:
        total = max(0, int(summary.get("total_tickets", 0)))
        biz_esc = int(summary.get("business_escalation_count", summary.get("escalation_count", 0)))
        ml_rev_only = int(summary.get("ml_confidence_review_count", 0))
        needs_rev_total = int(summary.get("human_review_count", 0))
        esc_rate = (biz_esc / total * 100.0) if total > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Tickets", total)
        m2.metric("Business Escalations", f"{biz_esc} ({esc_rate:.1f}%)")
        m3.metric("ML Confidence Reviews (Only)", ml_rev_only)
        m4.metric("Total Needs-Review Flags", needs_rev_total)
        st.caption(
            "`Business Escalations` (`escalation_required=True`) and `Total Needs-Review Flags` "
            "(`needs_review=True`) are independent signals and are not additive when both are true on a ticket."
        )

        routing_dfs = build_routing_chart_dfs(summary)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Routing Team Counts**")
            st.bar_chart(routing_dfs["routing_team"].set_index("Team"))
        with c2:
            st.markdown("**Operational Priority Counts**")
            st.bar_chart(routing_dfs["operational_priority"].set_index("Operational Priority"))

        st.markdown("**Escalation & Review Semantics Breakdown**")
        st.dataframe(
            build_escalation_breakdown_df(summary),
            use_container_width=True,
            hide_index=True,
        )

        if recent_tickets:
            esc_levels = Counter(str(t.get("escalation_level", "Unknown")) for t in recent_tickets)
            st.markdown("**Escalation Level Distribution (Recent Tickets)**")
            st.dataframe(
                pd.DataFrame(sorted(esc_levels.items()), columns=["Escalation Level", "Count"]),
                use_container_width=True,
                hide_index=True,
            )

            critical_rows = [
                {
                    "correlation_id": t.get("correlation_id"),
                    "ticket_id": t.get("ticket_id"),
                    "routing_team": t.get("routing_team"),
                    "escalation_level": t.get("escalation_level"),
                    "rag_status": t.get("rag_status"),
                    "timestamp_utc": t.get("timestamp_utc"),
                }
                for t in recent_tickets
                if t.get("operational_priority") == "Critical"
            ]
            st.markdown("**Critical-Priority Tickets**")
            if critical_rows:
                st.dataframe(pd.DataFrame(critical_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No Critical-priority tickets in the recent window.")

    st.divider()
    with st.expander("Default Intent-to-Team Routing Reference (Display Only)"):
        st.table(pd.DataFrame(ROUTING_MAPPING_REFERENCE))
