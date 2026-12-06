"""Tab 3: Routing & Escalation — Live Decision Engine routing and escalation visibility."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
import streamlit as st

ROUTING_MAPPING_REFERENCE = [
    {"Domain / Effective Intent": "Billing", "Assigned Routing Team": "Finance"},
    {"Domain / Effective Intent": "Technical", "Assigned Routing Team": "Technical Support"},
    {"Domain / Effective Intent": "Account", "Assigned Routing Team": "Account Support"},
    {"Domain / Effective Intent": "Service", "Assigned Routing Team": "Service Operations"},
    {"Domain / Effective Intent": "General", "Assigned Routing Team": "General Support"},
]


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
        esc_count = int(summary.get("escalation_count", 0))
        rev_count = int(summary.get("human_review_count", 0))
        esc_rate = (esc_count / total * 100.0) if total > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Tickets", total)
        m2.metric("Escalated Tickets", esc_count)
        m3.metric("Escalation Rate", f"{esc_rate:.1f}%")
        m4.metric("Human Review Count", rev_count)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Routing Team Counts**")
            rt_items = sorted(summary.get("routing_team_counts", {}).items())
            if rt_items:
                st.bar_chart(pd.DataFrame(rt_items, columns=["Team", "Count"]).set_index("Team"))
            else:
                st.info("No routing data yet.")
        with c2:
            st.markdown("**Operational Priority Counts**")
            op_items = sorted(summary.get("operational_priority_counts", {}).items())
            if op_items:
                st.bar_chart(pd.DataFrame(op_items, columns=["Operational Priority", "Count"]).set_index("Operational Priority"))
            else:
                st.info("No operational priority data yet.")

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
