"""API route handlers package."""

from src.api.routes.classify import router as classify_router
from src.api.routes.decision import router as decision_router
from src.api.routes.health import router as health_router

__all__ = ["classify_router", "decision_router", "health_router"]
