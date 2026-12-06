"""Analytics service delegating SQL aggregation and queries to TicketHistoryStore."""

from __future__ import annotations

from typing import Any

from src.api.services.history_store import TicketHistoryStore


class AnalyticsService:
    """Read-only analytics service backed by TicketHistoryStore."""

    def __init__(self, history_store: TicketHistoryStore) -> None:
        self.history_store = history_store

    def get_summary(self) -> dict[str, Any]:
        """Return aggregate live ticket outcome statistics."""
        return self.history_store.get_summary()

    def get_recent_tickets(self, limit: int = 50, order: str = "desc") -> dict[str, Any]:
        """Return recent PII-free ticket records."""
        ascending = order.lower() == "asc"
        tickets = self.history_store.get_recent_tickets(limit=limit, ascending=ascending)
        return {"count": len(tickets), "tickets": tickets}
