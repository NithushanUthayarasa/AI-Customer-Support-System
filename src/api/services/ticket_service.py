"""End-to-end ticket processing orchestration service."""

from __future__ import annotations

import time
import uuid
from typing import Any

from src.api.services.audit_logger import AuditEvent, AuditLogger
from src.api.services.decision_service import DecisionService
from src.api.services.history_store import TicketHistoryStore
from src.api.services.rag_service import RAGService


class TicketService:
    """Orchestrates ML classification, Decision Engine routing, RAG resolution, and auditing."""

    def __init__(
        self,
        decision_service: DecisionService,
        rag_service: RAGService,
        audit_logger: AuditLogger,
        history_store: TicketHistoryStore | None = None,
    ) -> None:
        self.decision_service = decision_service
        self.rag_service = rag_service
        self.audit_logger = audit_logger
        self.history_store = history_store

    def process_ticket(
        self,
        subject: str,
        description: str,
        ticket_id: str | None = None,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Process a support ticket end-to-end using pre-initialized services."""
        t0 = time.perf_counter()
        corr_id = (correlation_id or "").strip() or str(uuid.uuid4())

        # 1. Classification + Decision Engine (single ML pass via DecisionService.decide)
        decision = self.decision_service.decide(subject, description)
        ml_summary = decision["ml_supporting_summary"]
        classification = {
            "intent": {
                "label": ml_summary["intent"]["label"],
                "confidence": ml_summary["intent"]["confidence"],
            },
            "sentiment": {
                "label": ml_summary["sentiment"]["label"],
                "score": ml_summary["sentiment"]["score"],
                "score_type": "decision_function_margin",
            },
            "priority": {
                "label": ml_summary["priority_supporting_only"]["label"],
                "confidence": ml_summary["priority_supporting_only"]["confidence"],
                "supporting_only": True,
            },
        }

        # 2. Construct RAG query from validated subject + description
        subj_clean = subject.strip()
        desc_clean = description.strip()
        rag_query = f"{subj_clean} {desc_clean}".strip() if subj_clean else desc_clean

        # 3. Grounded RAG resolution (TF-IDF default)
        resolution = self.rag_service.resolve(rag_query)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        # 4. Emit PII-free structured audit event (never logs raw subject/description/query)
        audit_event = AuditEvent(
            correlation_id=corr_id,
            timestamp_utc=AuditLogger.utc_now_iso(),
            event_type="ticket_processed",
            endpoint="/api/v1/tickets/process",
            processing_outcome="success",
            intent_label=classification["intent"]["label"],
            sentiment_label=classification["sentiment"]["label"],
            priority_label=classification["priority"]["label"],
            operational_priority=decision["operational_priority"],
            routing_team=decision["routing_team"],
            escalation_required=bool(decision["escalation_required"]),
            escalation_level=decision["escalation_level"],
            needs_review=bool(decision["needs_review"]),
            escalation_reason_type=str(decision["escalation_reason_type"]),
            rag_status=resolution["status"],
            citation_document_ids=list(resolution["used_document_ids"]),
            processing_latency_ms=total_ms,
        )
        self.audit_logger.record(audit_event)

        # 5. Persist PII-free outcome for dashboard analytics (never break ticket processing)
        if self.history_store is not None:
            try:
                store_record = audit_event.to_dict()
                store_record["ticket_id"] = ticket_id
                self.history_store.insert_outcome(store_record)
            except Exception:
                pass

        return {
            "ticket_id": ticket_id,
            "correlation_id": corr_id,
            "classification": classification,
            "decision": decision,
            "resolution": resolution,
            "processing_latency_ms": total_ms,
        }
