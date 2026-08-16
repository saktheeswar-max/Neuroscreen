"""Health check endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status for monitoring and tests."""
    return {
        "status": "ok",
        "service": "NeuroScreen API",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
