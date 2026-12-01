"""SQLAlchemy engine, session factory, and FastAPI database dependency."""

from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def _build_engine():
    settings = get_settings()

    if settings.database_url.startswith("sqlite"):
        return create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False},
        )

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
    )


engine = _build_engine()

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def init_db() -> None:
    """Create all registered database tables if they do not exist."""

    from app.database import auth_models, models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_sensor_optional_columns()


def _ensure_sensor_optional_columns() -> None:
    """Add new nullable columns to existing SQLite tables if missing."""
    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())

    table_additions: dict[str, dict[str, str]] = {
        "patients": {
            "geofence_lat": "FLOAT",
            "geofence_lon": "FLOAT",
            "geofence_radius_m": "FLOAT",
        },
        "sensor_data": {
            "latitude": "FLOAT",
            "longitude": "FLOAT",
            "event_flag": "VARCHAR(32)",
            "step_count": "INTEGER",
            "distance_meters": "FLOAT",
            "activity_mode": "VARCHAR(32)",
            "skin_temp_c": "FLOAT",
            "sleep_state": "VARCHAR(32)",
            "medication_taken": "BOOLEAN",
        },
    }

    with engine.begin() as conn:
        for table, additions in table_additions.items():
            if table not in table_names:
                continue
            existing = {col["name"] for col in inspector.get_columns(table)}
            for name, col_type in additions.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}"))


def get_db() -> Generator[Session, None, None]:
    """Yield a database session for FastAPI dependency injection."""

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
