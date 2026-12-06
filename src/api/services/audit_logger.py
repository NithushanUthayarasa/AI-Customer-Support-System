"""PII-free structured audit logging for ticket-processing API requests."""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class AuditEvent:
    """Structured, PII-free audit record for a processed support ticket."""

    correlation_id: str
    timestamp_utc: str
    event_type: str
    endpoint: str
    processing_outcome: str
    intent_label: str
    sentiment_label: str
    priority_label: str
    operational_priority: str
    routing_team: str
    escalation_required: bool
    escalation_level: str
    needs_review: bool
    rag_status: str
    citation_document_ids: list[str]
    processing_latency_ms: float
    escalation_reason_type: str = "NONE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditLogger:
    """Structured JSON logger with bounded in-memory inspection buffer.

    Storage & Limitations:
        Emits structured JSON lines to the standard Python logger ``api.audit`` and
        retains up to ``max_history`` recent events in a process-local in-memory
        deque. This is NOT persistent, tamper-proof, or distributed storage;
        production deployments must attach a persistent log sink / SIEM handler.
    """

    def __init__(
        self,
        logger_name: str = "api.audit",
        max_history: int = 500,
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._events: deque[AuditEvent] = deque(maxlen=max_history)

    @property
    def recent_events(self) -> list[AuditEvent]:
        """Return a copy of recent in-memory audit events."""
        return list(self._events)

    def record(self, event: AuditEvent) -> bool:
        """Record an AuditEvent safely without crashing on logger/sink errors."""
        try:
            self._events.append(event)
            self._logger.info(json.dumps(event.to_dict(), sort_keys=True))
            return True
        except Exception:
            # Never propagate logging failures or expose sensitive details.
            return False

    @staticmethod
    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
