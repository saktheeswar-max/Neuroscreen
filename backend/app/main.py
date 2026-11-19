"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.auth import router as auth_router
from app.api.health import router as health_router
from app.api.multiclass_prediction import router as multiclass_prediction_router
from app.api.patient import router as patient_router
from app.api.prediction import router as prediction_router
from app.api.sensor import router as sensor_router
from app.core.config import get_settings
from app.database.database import init_db
from app.services.prediction_service import prediction_service
from app.services.xgboost_prediction_service import xgboost_prediction_service
from app.utils.logging_config import setup_logging


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize application resources and load prediction models."""

    settings = get_settings()

    setup_logging("DEBUG" if settings.debug else "INFO")

    logger.info(
        "Starting %s v%s (%s)",
        settings.app_name,
        __version__,
        settings.app_env,
    )

    init_db()
    logger.info("Database initialized (tables created if missing).")

    try:
        prediction_service.load_model()
        logger.info("CNN prediction model loaded successfully.")
    except Exception:
        logger.exception("Failed to load CNN prediction model.")
        logger.warning("CNN prediction service is unavailable.")

    try:
        xgboost_prediction_service.load_model()
        logger.info("XGBoost prediction model loaded successfully.")
    except Exception:
        logger.exception("Failed to load XGBoost prediction model.")
        logger.warning("XGBoost prediction service is unavailable.")

    yield

    logger.info("Shutting down %s", settings.app_name)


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

    allowed_origins = [
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Core APIs
    app.include_router(health_router)
    app.include_router(patient_router)
    app.include_router(sensor_router)

    # Authentication API
    app.include_router(auth_router)

    # Existing prediction APIs
    app.include_router(prediction_router)
    app.include_router(multiclass_prediction_router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Log and return a safe response for unexpected errors."""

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
