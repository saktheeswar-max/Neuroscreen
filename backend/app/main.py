"""FastAPI application entry point."""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.auth import router as auth_router
from app.api.health import router as health_router
from app.api.inference import router as inference_router
from app.api.multiclass_prediction import router as multiclass_prediction_router
from app.api.patient import router as patient_router
from app.api.prediction import router as prediction_router
from app.api.sensor import router as sensor_router
from app.background.inference_scheduler import start_scheduler, stop_scheduler
from app.core.config import get_settings
from app.core.rate_limit import rate_limiter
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
    settings.validate_production_settings()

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

    start_scheduler()

    yield

    stop_scheduler()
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

    allowed_origins = settings.cors_origin_list

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_monitoring_and_rate_limit(request: Request, call_next):
        runtime_settings = get_settings()
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()

        if (
            runtime_settings.rate_limit_enabled
            and runtime_settings.app_env.strip().lower() != "test"
        ):
            client_host = request.client.host if request.client else "unknown"
            path = request.url.path
            method = request.method.upper()
            bucket_limit: tuple[str, int] | None = None

            if method == "POST" and path == "/auth/login":
                bucket_limit = (f"auth:{client_host}", runtime_settings.rate_limit_auth_per_minute)
            elif method == "POST" and path.startswith("/api/sensor-data"):
                bucket_limit = (f"ingest:{client_host}", runtime_settings.rate_limit_ingest_per_minute)
            elif method == "POST" and path.startswith("/prediction/"):
                bucket_limit = (f"predict:{client_host}", runtime_settings.rate_limit_predict_per_minute)

            if bucket_limit is not None:
                key, limit = bucket_limit
                allowed, retry_after = rate_limiter.allow(key, limit=limit)
                if not allowed:
                    return JSONResponse(
                        status_code=429,
                        headers={
                            "Retry-After": str(retry_after),
                            "X-Request-ID": request_id,
                        },
                        content={"detail": "Rate limit exceeded. Please try again shortly."},
                    )

        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    # Core APIs
    app.include_router(health_router)
    app.include_router(patient_router)
    app.include_router(sensor_router)

    # Authentication API
    app.include_router(auth_router)

    # Existing prediction APIs
    app.include_router(prediction_router)
    app.include_router(multiclass_prediction_router)
    app.include_router(inference_router)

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
