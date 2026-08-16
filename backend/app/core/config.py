"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the NeuroScreen backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_name: str = "NeuroScreen"
    debug: bool = True

    database_url: str = "sqlite:///./neuroscreen.db"

    firebase_project_id: str = ""
    firebase_private_key: str = ""
    firebase_client_email: str = ""
    firebase_database_url: str = ""

    model_path: str = ""

    cors_origins: str = (
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500"
    )

    sensor_heart_rate_min: float = Field(default=30.0, ge=0)
    sensor_heart_rate_max: float = Field(default=220.0, ge=0)
    sensor_spo2_min: float = Field(default=70.0, ge=0, le=100)
    sensor_spo2_max: float = Field(default=100.0, ge=0, le=100)
    sensor_query_default_limit: int = Field(default=100, ge=1)
    sensor_query_max_limit: int = Field(default=500, ge=1)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def firebase_configured(self) -> bool:
        """Return True when minimum Firebase credentials are present."""
        return bool(
            self.firebase_project_id
            and self.firebase_client_email
            and self.firebase_private_key
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
