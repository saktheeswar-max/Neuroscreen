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
from app.api.prediction import router as prediction_router
from app.api.sensor import router as sensor_router
from app.core.config import get_settings
from app.database.database import init_db
from app.services.prediction_service import prediction_service
from app.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize resources on startup and clean up on shutdown."""

    settings = get_settings()

    # ========================================================
    # LOGGING
    # ========================================================

    setup_logging(
        "DEBUG" if settings.debug else "INFO"
    )

    logger.info(
        "Starting %s v%s (%s)",
        settings.app_name,
        __version__,
        settings.app_env,
    )

    # ========================================================
    # DATABASE
    # ========================================================

    init_db()

    logger.info(
        "Database initialized (tables created if missing)"
    )

    # ========================================================
    # CNN MODEL
    # ========================================================

    try:
        prediction_service.load_model()

        logger.info(
            "CNN prediction model loaded successfully."
        )

    except Exception:
        logger.exception(
            "Failed to load CNN prediction model."
        )

        # We do not stop the API completely.
        # The /prediction/status endpoint can still report
        # that the model is unavailable.
        logger.warning(
            "NeuroScreen API started, but CNN prediction "
            "service is unavailable."
        )

    # ========================================================
    # APPLICATION RUNNING
    # ========================================================

    yield

    # ========================================================
    # SHUTDOWN
    # ========================================================

    logger.info(
        "Shutting down %s",
        settings.app_name,
    )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "IoT-based neurological screening and remote healthcare "
            "monitoring research prototype. "
            "Not a medical diagnostic device."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    # ========================================================
    # CORS
    # ========================================================

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ========================================================
    # API ROUTERS
    # ========================================================

    app.include_router(health_router)
    app.include_router(patient_router)
    app.include_router(sensor_router)
    app.include_router(prediction_router)

    # ========================================================
    # GLOBAL EXCEPTION HANDLER
    # ========================================================

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Handle unexpected application errors."""

        logger.exception(
            "Unhandled error on %s %s",
            request.method,
            request.url.path,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": "An internal server error occurred.",
                "path": str(request.url.path),
            },
        )

    return app


app = create_app()