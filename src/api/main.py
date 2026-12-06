"""FastAPI application entry point and lifespan configuration (Task 4.3B)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.api.config import APISettings, DEFAULT_SETTINGS
from src.api.routes.analytics import router as analytics_router
from src.api.routes.classify import router as classify_router
from src.api.routes.decision import router as decision_router
from src.api.routes.health import router as health_router
from src.api.routes.resolve import router as resolve_router
from src.api.routes.tickets import router as tickets_router
from src.api.schemas.common import ErrorResponse
from src.api.services.audit_logger import AuditLogger
from src.api.services.history_store import (
    DEFAULT_HISTORY_DB_PATH,
    HistoryStoreUnavailableError,
    TicketHistoryStore,
)
from src.api.services.model_registry import ModelRegistry, ServiceNotReadyError

logger = logging.getLogger(__name__)


def create_app(
    settings: APISettings = DEFAULT_SETTINGS,
    registry: ModelRegistry | None = None,
    history_db_path: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with lifespan initialization."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_registry = registry or ModelRegistry(settings=settings)
        active_registry.initialize()
        application.state.registry = active_registry
        application.state.audit_logger = AuditLogger()

        store = TicketHistoryStore(db_path=history_db_path or DEFAULT_HISTORY_DB_PATH)
        try:
            store.initialize()
            application.state.history_store = store
        except HistoryStoreUnavailableError:
            application.state.history_store = None

        yield

        if getattr(application.state, "history_store", None) is not None:
            application.state.history_store.close()

    application = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        lifespan=lifespan,
    )

    @application.exception_handler(ServiceNotReadyError)
    async def service_not_ready_handler(
        request: Request,
        exc: ServiceNotReadyError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error="service_unavailable",
                detail="Required service subsystem is not ready.",
            ).model_dump(),
        )

    @application.exception_handler(HistoryStoreUnavailableError)
    async def history_store_unavailable_handler(
        request: Request,
        exc: HistoryStoreUnavailableError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error="service_unavailable",
                detail="Analytics history store is not available.",
            ).model_dump(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled exception while processing request.")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="internal_server_error",
                detail="An unexpected error occurred.",
            ).model_dump(),
        )

    application.include_router(health_router)
    application.include_router(classify_router)
    application.include_router(decision_router)
    application.include_router(resolve_router)
    application.include_router(tickets_router)
    application.include_router(analytics_router)
    return application


app = create_app()
