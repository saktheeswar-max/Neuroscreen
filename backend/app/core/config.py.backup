"""
NeuroScreen application configuration.

Centralized settings for:
    - Application
    - Environment
    - Database
    - CORS
    - CNN prediction model
    - Sensor validation
    - Sensor query limits
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    # ============================================================
    # APPLICATION
    # ============================================================

    app_name: str = Field(
        default="NeuroScreen API",
    )

    app_version: str = Field(
        default="0.1.0",
    )

    app_env: str = Field(
        default="development",
    )

    debug: bool = Field(
        default=True,
    )

    # ============================================================
    # CORS
    # ============================================================

    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a list."""

        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    # ============================================================
    # DATABASE
    # ============================================================

    database_url: str = Field(
        default="sqlite:///./neuroscreen.db",
    )

    # ============================================================
    # CNN MODEL
    # ============================================================

    model_path: str = Field(
        default="",
    )

    # ============================================================
    # SENSOR VALIDATION
    # ============================================================

    sensor_heart_rate_min: float = Field(
        default=30.0,
        ge=0,
    )

    sensor_heart_rate_max: float = Field(
        default=220.0,
        ge=0,
    )

    sensor_spo2_min: float = Field(
        default=70.0,
        ge=0,
    )

    sensor_spo2_max: float = Field(
        default=100.0,
        le=100,
    )

    # ============================================================
    # SENSOR QUERY LIMITS
    # ============================================================

    sensor_query_default_limit: int = Field(
        default=100,
        ge=1,
    )

    # IMPORTANT:
    #
    # The NeuroScreen CNN requires exactly 512 sensor samples.
    # Therefore the maximum query limit must be >= 512.
    #
    # We use 1000 so the API can retrieve a complete CNN window
    # and still allow larger future queries.
    sensor_query_max_limit: int = Field(
        default=1000,
        ge=512,
    )

    # ============================================================
    # PYDANTIC SETTINGS
    # ============================================================

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# ================================================================
# SETTINGS SINGLETON
# ================================================================


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()