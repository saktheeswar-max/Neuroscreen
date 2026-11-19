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
        default="http://localhost:3000,http://127.0.0.1:3000"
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

    # Authentication
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_issuer: str = Field(default="neuroscreen-api")

    # ESP32 device authentication
    sensor_device_api_key: str = Field(default="")

    # Sensor validation
    sensor_heart_rate_min: float = Field(default=30.0, ge=0)
    sensor_heart_rate_max: float = Field(default=220.0, ge=0)
    sensor_spo2_min: float = Field(default=70.0, ge=0)
    sensor_spo2_max: float = Field(default=100.0, le=100)

    # Sensor query limits
    sensor_query_default_limit: int = Field(default=100, ge=1)
    sensor_query_max_limit: int = Field(default=1000, ge=512)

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
