"""Tests for Phase 5 cloud deployment readiness features."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.rate_limit import SlidingWindowRateLimiter, rate_limiter
from app.services.prediction_service import prediction_service
from app.services.xgboost_prediction_service import xgboost_prediction_service


def test_readiness_endpoint_returns_200_when_db_and_models_ready(
    client: TestClient,
) -> None:
    prediction_service.load_model()
    xgboost_prediction_service.load_model()

    response = client.get("/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["database"] == "ok"
    assert data["models"]["cnn_loaded"] is True
    assert data["models"]["xgboost_loaded"] is True


def test_readiness_endpoint_returns_503_when_model_unloaded(
    client: TestClient,
    monkeypatch,
) -> None:
    monkeypatch.setattr(prediction_service, "model", None)

    response = client.get("/health/ready")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["models"]["cnn_loaded"] is False


def test_request_id_header_is_returned(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "trace-12345"})
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID") == "trace-12345"

    auto_response = client.get("/health")
    assert auto_response.headers.get("X-Request-ID")


def test_production_settings_validation_rejects_insecure_defaults() -> None:
    insecure = Settings(
        app_env="production",
        debug=True,
        jwt_secret_key="short",
        sensor_device_api_key="",
        cors_origins="*",
        database_url="sqlite:///./neuroscreen.db",
    )
    with pytest.raises(RuntimeError, match="Invalid production configuration"):
        insecure.validate_production_settings()


def test_production_settings_validation_accepts_secure_config() -> None:
    secure = Settings(
        app_env="production",
        debug=False,
        jwt_secret_key="a" * 32,
        sensor_device_api_key="b" * 24,
        cors_origins="https://app.neuroscreen.example",
        database_url="postgresql+psycopg://user:pass@db.example:5432/neuroscreen",
    )
    secure.validate_production_settings()


def test_sliding_window_rate_limiter_enforces_limit() -> None:
    limiter = SlidingWindowRateLimiter()
    assert limiter.allow("auth:1.2.3.4", limit=2)[0] is True
    assert limiter.allow("auth:1.2.3.4", limit=2)[0] is True
    allowed, retry_after = limiter.allow("auth:1.2.3.4", limit=2)
    assert allowed is False
    assert retry_after >= 1


def test_rate_limit_middleware_returns_429_when_enabled(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.core.config import get_settings

    rate_limiter.reset()
    settings = get_settings()
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_auth_per_minute", 2)

    try:
        for _ in range(2):
            res = client.post(
                "/auth/login",
                data={"username": "nobody@example.com", "password": "wrongpassword12"},
            )
            assert res.status_code == 401

        blocked = client.post(
            "/auth/login",
            data={"username": "nobody@example.com", "password": "wrongpassword12"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
    finally:
        rate_limiter.reset()
