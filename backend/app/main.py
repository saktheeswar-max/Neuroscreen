"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.health import router as health_router
from app.api.patient import router as patient_router
from app.api.sensor import router as sensor_router
from app.core.config import get_settings
from app.database.database import init_db
from app.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize resources on startup and clean up on shutdown."""
    settings = get_settings()
    setup_logging("DEBUG" if settings.debug else "INFO")
    logger.info("Starting %s v%s (%s)", settings.app_name, __version__, settings.app_env)
    init_db()
    logger.info("Database initialized (tables created if missing)")
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "IoT-based neurological screening and remote healthcare monitoring "
            "research prototype. Not a medical diagnostic device."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(patient_router)
    app.include_router(sensor_router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An internal server error occurred.",
                "path": str(request.url.path),
            },
        )

    return app


app = create_app()
