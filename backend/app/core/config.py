"""NeuroScreen application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = Field(default="NeuroScreen API")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=True)

    cors_origins: str = Field(
        default="http://127.0.0.1:5500,http://localhost:5500,http://localhost:3000,http://127.0.0.1:3000"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    database_url: str = Field(default="sqlite:///./neuroscreen.db")
    model_path: str = Field(default="")
    xgboost_model_dir: str = Field(default="")

    # Authentication
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_issuer: str = Field(default="neuroscreen-api")

    # ESP32 device authentication
    sensor_device_api_key: str = Field(default="")

    # Rate limiting (per-IP fixed/sliding window)
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_auth_per_minute: int = Field(default=20, ge=1)
    rate_limit_ingest_per_minute: int = Field(default=600, ge=1)
    rate_limit_predict_per_minute: int = Field(default=60, ge=1)

    # Sensor validation
    sensor_heart_rate_min: float = Field(default=30.0, ge=0)
    sensor_heart_rate_max: float = Field(default=220.0, ge=0)
    sensor_spo2_min: float = Field(default=70.0, ge=0)
    sensor_spo2_max: float = Field(default=100.0, le=100)

    # Sensor query limits
    sensor_query_default_limit: int = Field(default=100, ge=1)
    sensor_query_max_limit: int = Field(default=1000, ge=512)

    # Automated inference scheduler
    inference_scheduler_enabled: bool = Field(default=True)
    inference_poll_interval_seconds: int = Field(default=60, ge=5, le=3600)

    # Personal neurological baseline engine
    baseline_min_windows: int = Field(default=5, ge=2, le=100)
    baseline_deviation_z_threshold: float = Field(default=2.5, ge=1.0, le=10.0)
    baseline_persistence_count: int = Field(default=3, ge=1, le=20)

    # Optional caregiver push notifications (Telegram / Webhook)
    caregiver_webhook_url: str = Field(default="")
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    def validate_production_settings(self) -> None:
        """Fail fast on insecure configuration when running in production."""
        if self.app_env.strip().lower() != "production":
            return

        errors: list[str] = []
        if self.debug:
            errors.append("DEBUG must be false in production.")
        if not self.jwt_secret_key or len(self.jwt_secret_key) < 32:
            errors.append("JWT_SECRET_KEY must be at least 32 characters in production.")
        if not self.sensor_device_api_key or len(self.sensor_device_api_key) < 16:
            errors.append("SENSOR_DEVICE_API_KEY must be at least 16 characters in production.")
        if not self.cors_origin_list or "*" in self.cors_origin_list:
            errors.append("CORS_ORIGINS must specify explicit origins (no '*') in production.")
        if self.database_url.startswith("sqlite"):
            errors.append("DATABASE_URL should use a persistent client/server database (e.g. PostgreSQL) in production.")

        if errors:
            raise RuntimeError("Invalid production configuration: " + " ".join(errors))

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
