"""API route handlers package."""

from src.api.routes.analytics import router as analytics_router
from src.api.routes.classify import router as classify_router
from src.api.routes.decision import router as decision_router
from src.api.routes.health import router as health_router
from src.api.routes.resolve import router as resolve_router
from src.api.routes.tickets import router as tickets_router

__all__ = [
    "analytics_router",
    "classify_router",
    "decision_router",
    "health_router",
    "resolve_router",
    "tickets_router",
]
