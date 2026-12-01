"""Health and readiness check endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.services.prediction_service import prediction_service
from app.services.xgboost_prediction_service import xgboost_prediction_service

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return liveness status for monitoring and tests."""
    return {
        "status": "ok",
        "service": "NeuroScreen API",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health/ready")
def readiness_check(db: Session = Depends(get_db)) -> JSONResponse:
    """Verify database connectivity and ML model availability for cloud probes."""
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    cnn_loaded = prediction_service.is_loaded
    xgb_loaded = xgboost_prediction_service.is_loaded
    ready = db_ok and cnn_loaded and xgb_loaded

    payload = {
        "status": "ready" if ready else "degraded",
        "database": "ok" if db_ok else "unavailable",
        "models": {
            "cnn_loaded": cnn_loaded,
            "xgboost_loaded": xgb_loaded,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )
