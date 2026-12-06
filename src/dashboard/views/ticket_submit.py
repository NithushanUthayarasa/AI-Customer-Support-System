"""Tab 5: Ticket Processing — Interactive form calling POST /api/v1/tickets/process."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.dashboard.api_client import DashboardAPIClient, DashboardAPIError


def format_ticket_result(result: dict[str, Any]) -> dict[str, Any]:
    """Extract safe display fields from POST /api/v1/tickets/process response (no PII)."""
    cls = result.get("classification", {})
    dec = result.get("decision", {})
    res = result.get("resolution", {})

    return {
        "ticket_id": result.get("ticket_id"),
        "correlation_id": result.get("correlation_id"),
        "processing_latency_ms": result.get("processing_latency_ms"),
        "classification": {
            "intent_label": cls.get("intent", {}).get("label"),
            "intent_confidence": cls.get("intent", {}).get("confidence"),
            "sentiment_label": cls.get("sentiment", {}).get("label"),
            "sentiment_score": cls.get("sentiment", {}).get("score"),
            "sentiment_score_type": cls.get("sentiment", {}).get("score_type"),
            "priority_label": cls.get("priority", {}).get("label"),
            "priority_confidence": cls.get("priority", {}).get("confidence"),
            "priority_supporting_only": cls.get("priority", {}).get("supporting_only", True),
            "operational_priority": dec.get("operational_priority"),
        },
        "routing": {
            "routing_team": dec.get("routing_team"),
            "escalation_required": dec.get("escalation_required"),
            "escalation_level": dec.get("escalation_level"),
            "needs_review": dec.get("needs_review"),
            "escalation_reason_type": dec.get("escalation_reason_type"),
            "recommended_action": list(dec.get("recommended_action") or []),
            "decision_reason": list(dec.get("decision_reason") or []),
        },
        "rag": {
            "status": res.get("status"),
            "evidence_decision": res.get("evidence_decision"),
            "response": res.get("response"),
            "citations": list(res.get("citations") or []),
            "used_document_ids": list(res.get("used_document_ids") or []),
            "grounding_confidence": res.get("grounding_confidence"),
            "abstention_reason": res.get("abstention_reason"),
        },
    }


def render_ticket_submit_tab(client: DashboardAPIClient) -> None:
    """Render interactive ticket submission form and structured results."""
    st.subheader("Submit Customer Support Ticket")
    st.caption("Calls `POST /api/v1/tickets/process` on the FastAPI backend.")

    with st.form("ticket_process_form"):
        subject = st.text_input("Subject (optional)", max_chars=300, placeholder="e.g., Duplicate subscription charge")
        description = st.text_area(
            "Description (required)",
            max_chars=5000,
            height=130,
            placeholder="Describe the customer issue...",
        )
        ticket_id_raw = st.text_input("Ticket ID (optional)", max_chars=100, placeholder="e.g., TKT-1042")
        submitted = st.form_submit_button("Process Ticket", type="primary")

    if submitted:
        if not description.strip():
            st.error("Please enter a non-empty ticket description.")
            return
        ticket_id = ticket_id_raw.strip() or None
        try:
            raw_result = client.process_ticket(
                subject=subject,
                description=description,
                ticket_id=ticket_id,
            )
            st.session_state["last_ticket_result"] = format_ticket_result(raw_result)
        except DashboardAPIError as exc:
            st.error(exc.message)
            return
        except Exception:
            st.error("An unexpected error occurred while processing the ticket.")
            return

    formatted = st.session_state.get("last_ticket_result")
    if not formatted:
        return

    c = formatted["classification"]
    r = formatted["routing"]
    rag = formatted["rag"]

    st.divider()
    st.caption(
        f"Correlation ID: `{formatted['correlation_id']}` | "
        f"Ticket ID: `{formatted['ticket_id'] or 'N/A'}` | "
        f"Latency: `{formatted['processing_latency_ms']:.2f} ms`"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Classification")
        st.write(f"**Intent:** `{c['intent_label']}` (confidence: `{c['intent_confidence']:.4f}`)")
        st.write(
            f"**Sentiment:** `{c['sentiment_label']}` "
            f"(score: `{c['sentiment_score']:.4f}`, `{c['sentiment_score_type']}`)"
        )
        st.write(
            f"**ML Priority:** `{c['priority_label']}` "
            f"(confidence: `{c['priority_confidence']:.4f}`, supporting_only=`{c['priority_supporting_only']}`)"
        )
        st.write(f"**Operational Priority:** `{c['operational_priority']}`")

    with col2:
        st.markdown("#### Routing & Escalation")
        st.write(f"**Routing Team:** `{r['routing_team']}`")
        st.write(f"**Escalation Required:** `{r['escalation_required']}`")
        st.write(f"**Escalation Level:** `{r['escalation_level']}`")
        st.write(f"**Human Review (`needs_review`):** `{r['needs_review']}`")
        st.write(f"**Escalation Reason Type:** `{r.get('escalation_reason_type') or 'N/A'}`")
        if r["recommended_action"]:
            st.write("**Recommended Actions:** " + "; ".join(r["recommended_action"]))

    st.markdown("#### RAG Resolution & Citations")
    rag_status = rag["status"]
    if rag_status == "ANSWERED":
        st.success(f"RAG Status: **ANSWERED** (Grounding Confidence: `{rag['grounding_confidence']:.4f}`)")
    elif rag_status == "ESCALATED":
        st.warning(f"RAG Status: **ESCALATED** (Reason: `{rag['abstention_reason'] or 'ambiguous_or_conflicting_evidence'}`)")
    else:
        st.info(f"RAG Status: **ABSTAINED** (Reason: `{rag['abstention_reason'] or 'insufficient_evidence'}`)")

    st.write(rag["response"])
    if rag["used_document_ids"]:
        st.write("**Used Document IDs:** " + ", ".join(f"`{doc_id}`" for doc_id in rag["used_document_ids"]))
    if rag["citations"]:
        st.table(rag["citations"])
    elif rag_status != "ANSWERED":
        st.caption("No citations emitted on abstained or escalated responses.")
