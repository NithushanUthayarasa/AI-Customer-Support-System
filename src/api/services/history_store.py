"""Persistent, PII-free SQLite ticket outcome history store (Task 4.4B).

Prototype local storage for dashboard analytics. Not intended as enterprise
distributed persistence. Never stores raw subject, description, query, or PII.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from src.decision.decision_schemas import (
    CANONICAL_ESCALATION_REASON_TYPES,
    derive_escalation_reason_type,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_HISTORY_DB_PATH = PROJECT_ROOT / "data" / "runtime" / "ticket_history.db"

CANONICAL_INTENTS: tuple[str, ...] = ("Billing", "Technical", "Account", "Service", "General")
CANONICAL_SENTIMENTS: tuple[str, ...] = ("Positive", "Neutral", "Negative")
CANONICAL_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
CANONICAL_OPERATIONAL_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
CANONICAL_ROUTING_TEAMS: tuple[str, ...] = (
    "Finance",
    "Technical Support",
    "Account Support",
    "Service Operations",
    "Customer Support",
)

logger = logging.getLogger(__name__)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ticket_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    correlation_id TEXT NOT NULL,
    ticket_id TEXT,
    timestamp_utc TEXT NOT NULL,
    intent_label TEXT NOT NULL,
    sentiment_label TEXT NOT NULL,
    priority_label TEXT NOT NULL,
    operational_priority TEXT NOT NULL,
    routing_team TEXT NOT NULL,
    escalation_required INTEGER NOT NULL,
    escalation_level TEXT NOT NULL,
    needs_review INTEGER NOT NULL,
    escalation_reason_type TEXT NOT NULL DEFAULT 'NONE',
    rag_status TEXT NOT NULL,
    citation_document_ids TEXT NOT NULL,
    processing_latency_ms REAL NOT NULL
);
"""

_CREATE_IDX_SQL = """
CREATE INDEX IF NOT EXISTS idx_ticket_outcomes_id_desc ON ticket_outcomes (id DESC);
"""

_CREATE_CORR_IDX_SQL = """
CREATE INDEX IF NOT EXISTS idx_ticket_outcomes_correlation_id ON ticket_outcomes (correlation_id);
"""


def _with_canonical_counts(observed: dict[str, int], canonical: tuple[str, ...]) -> dict[str, int]:
    """Ensure all canonical categories are present with 0 when absent, preserving any extra keys."""
    result = {key: int(observed.get(key, 0)) for key in canonical}
    for key, val in observed.items():
        if key not in result:
            result[key] = int(val)
    return result


class HistoryStoreUnavailableError(RuntimeError):
    """Raised when the SQLite ticket history store is unavailable or corrupted."""


class TicketHistoryStore:
    """Thread-safe SQLite store for PII-free processed ticket outcomes."""

    def __init__(self, db_path: Path = DEFAULT_HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self.is_ready: bool = False

    def initialize(self) -> None:
        """Create database directory/table if missing and verify integrity."""
        with self._lock:
            if self._conn is not None and self.is_ready:
                return
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(_CREATE_TABLE_SQL)
                cols = {r[1] for r in conn.execute("PRAGMA table_info(ticket_outcomes)").fetchall()}
                if "escalation_reason_type" not in cols:
                    conn.execute(
                        "ALTER TABLE ticket_outcomes ADD COLUMN escalation_reason_type TEXT NOT NULL DEFAULT 'NONE';"
                    )
                conn.execute(_CREATE_IDX_SQL)
                conn.execute(_CREATE_CORR_IDX_SQL)
                conn.commit()
                self._conn = conn
                self.is_ready = True
            except Exception as exc:
                self.is_ready = False
                self._conn = None
                logger.exception("Failed to initialize TicketHistoryStore.")
                raise HistoryStoreUnavailableError("History store initialization failed.") from exc

    def close(self) -> None:
        """Close the reusable SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self.is_ready = False

    def _require_conn(self) -> sqlite3.Connection:
        if not self.is_ready or self._conn is None:
            raise HistoryStoreUnavailableError("History store is not initialized.")
        return self._conn

    def insert_outcome(self, record: dict[str, Any]) -> bool:
        """Persist one PII-free ticket outcome idempotently by correlation_id."""
        try:
            with self._lock:
                conn = self._require_conn()
                corr_id = str(record.get("correlation_id") or "").strip() or str(uuid.uuid4())
                existing = conn.execute(
                    "SELECT 1 FROM ticket_outcomes WHERE correlation_id = ? LIMIT 1",
                    (corr_id,),
                ).fetchone()
                if existing is not None:
                    return True

                esc_req = bool(record["escalation_required"])
                needs_rev = bool(record["needs_review"])
                reason_type = str(record.get("escalation_reason_type") or "").strip() or derive_escalation_reason_type(
                    esc_req, needs_rev
                )
                citations_json = json.dumps(list(record.get("citation_document_ids", [])))
                conn.execute(
                    """
                    INSERT INTO ticket_outcomes (
                        correlation_id, ticket_id, timestamp_utc,
                        intent_label, sentiment_label, priority_label,
                        operational_priority, routing_team,
                        escalation_required, escalation_level, needs_review, escalation_reason_type,
                        rag_status, citation_document_ids, processing_latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        corr_id,
                        record.get("ticket_id"),
                        str(record["timestamp_utc"]),
                        str(record["intent_label"]),
                        str(record["sentiment_label"]),
                        str(record["priority_label"]),
                        str(record["operational_priority"]),
                        str(record["routing_team"]),
                        1 if esc_req else 0,
                        str(record["escalation_level"]),
                        1 if needs_rev else 0,
                        reason_type,
                        str(record["rag_status"]),
                        citations_json,
                        float(record["processing_latency_ms"]),
                    ),
                )
                conn.commit()
            return True
        except Exception:
            logger.exception("Failed to persist ticket outcome to TicketHistoryStore.")
            return False

    def get_recent_tickets(self, limit: int = 50, ascending: bool = False) -> list[dict[str, Any]]:
        """Query recent PII-free ticket outcomes ordered by insertion id."""
        order_sql = "ASC" if ascending else "DESC"
        try:
            with self._lock:
                conn = self._require_conn()
                rows = conn.execute(
                    f"""
                    SELECT
                        correlation_id, ticket_id, timestamp_utc,
                        intent_label, sentiment_label, priority_label,
                        operational_priority, routing_team,
                        escalation_required, escalation_level, needs_review, escalation_reason_type,
                        rag_status, citation_document_ids, processing_latency_ms
                    FROM ticket_outcomes
                    ORDER BY id {order_sql}
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        except HistoryStoreUnavailableError:
            raise
        except sqlite3.DatabaseError as exc:
            logger.exception("SQLite error while querying recent tickets.")
            raise HistoryStoreUnavailableError("History store query failed.") from exc

        results: list[dict[str, Any]] = []
        for row in rows:
            esc_req = bool(row["escalation_required"])
            needs_rev = bool(row["needs_review"])
            stored_reason = str(row["escalation_reason_type"] or "").strip()
            derived_reason = derive_escalation_reason_type(esc_req, needs_rev)
            reason_type = derived_reason if stored_reason in {"", "NONE"} and derived_reason != "NONE" else (stored_reason or derived_reason)
            results.append(
                {
                    "correlation_id": row["correlation_id"],
                    "ticket_id": row["ticket_id"],
                    "timestamp_utc": row["timestamp_utc"],
                    "intent_label": row["intent_label"],
                    "sentiment_label": row["sentiment_label"],
                    "priority_label": row["priority_label"],
                    "operational_priority": row["operational_priority"],
                    "routing_team": row["routing_team"],
                    "escalation_required": esc_req,
                    "escalation_level": row["escalation_level"],
                    "needs_review": needs_rev,
                    "escalation_reason_type": reason_type,
                    "rag_status": row["rag_status"],
                    "citation_document_ids": json.loads(row["citation_document_ids"]),
                    "processing_latency_ms": float(row["processing_latency_ms"]),
                }
            )
        return results

    def get_summary(self) -> dict[str, Any]:
        """Compute aggregate dashboard summary statistics across stored tickets."""
        try:
            with self._lock:
                conn = self._require_conn()
                agg_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_tickets,
                        COALESCE(SUM(escalation_required), 0) AS escalation_count,
                        COALESCE(SUM(needs_review), 0) AS human_review_count,
                        COALESCE(SUM(CASE WHEN escalation_required = 0 AND needs_review = 1 THEN 1 ELSE 0 END), 0) AS ml_confidence_review_count,
                        COALESCE(SUM(CASE WHEN escalation_required = 0 AND needs_review = 0 THEN 1 ELSE 0 END), 0) AS no_escalation_count,
                        COALESCE(AVG(processing_latency_ms), 0.0) AS avg_latency_ms
                    FROM ticket_outcomes
                    """
                ).fetchone()

                def _group_counts(col: str) -> dict[str, int]:
                    q_rows = conn.execute(
                        f"SELECT {col} AS k, COUNT(*) AS c FROM ticket_outcomes GROUP BY {col}"
                    ).fetchall()
                    return {str(r["k"]): int(r["c"]) for r in q_rows}

                intent_counts = _with_canonical_counts(_group_counts("intent_label"), CANONICAL_INTENTS)
                sentiment_counts = _with_canonical_counts(_group_counts("sentiment_label"), CANONICAL_SENTIMENTS)
                priority_counts = _with_canonical_counts(_group_counts("priority_label"), CANONICAL_PRIORITIES)
                op_priority_counts = _with_canonical_counts(
                    _group_counts("operational_priority"), CANONICAL_OPERATIONAL_PRIORITIES
                )
                routing_team_counts = _with_canonical_counts(
                    _group_counts("routing_team"), CANONICAL_ROUTING_TEAMS
                )
                rag_status_counts = _group_counts("rag_status")

                cit_rows = conn.execute("SELECT citation_document_ids FROM ticket_outcomes").fetchall()
                citation_counts: dict[str, int] = {}
                for cr in cit_rows:
                    for doc_id in json.loads(cr["citation_document_ids"]):
                        citation_counts[doc_id] = citation_counts.get(doc_id, 0) + 1
        except HistoryStoreUnavailableError:
            raise
        except sqlite3.DatabaseError as exc:
            logger.exception("SQLite error while aggregating summary.")
            raise HistoryStoreUnavailableError("History store aggregation failed.") from exc

        business_esc_count = int(agg_row["escalation_count"])
        ml_rev_only_count = int(agg_row["ml_confidence_review_count"])
        none_count = int(agg_row["no_escalation_count"])
        escalation_reason_counts = _with_canonical_counts(
            {
                "BUSINESS_ESCALATION": business_esc_count,
                "ML_CONFIDENCE_REVIEW": ml_rev_only_count,
                "NONE": none_count,
            },
            CANONICAL_ESCALATION_REASON_TYPES,
        )

        return {
            "total_tickets": int(agg_row["total_tickets"]),
            "intent_counts": intent_counts,
            "sentiment_counts": sentiment_counts,
            "priority_counts": priority_counts,
            "operational_priority_counts": op_priority_counts,
            "routing_team_counts": routing_team_counts,
            "escalation_count": business_esc_count,
            "human_review_count": int(agg_row["human_review_count"]),
            "business_escalation_count": business_esc_count,
            "ml_confidence_review_count": ml_rev_only_count,
            "escalation_reason_counts": escalation_reason_counts,
            "rag_status_counts": rag_status_counts,
            "citation_document_counts": citation_counts,
            "average_processing_latency_ms": round(float(agg_row["avg_latency_ms"]), 4),
        }
