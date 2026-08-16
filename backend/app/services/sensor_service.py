"""Sensor data persistence and query operations."""

from datetime import datetime

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import SensorData
from app.database.schemas import SensorDataCreate
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists


def create_sensor_record(db: Session, payload: SensorDataCreate) -> SensorData:
    """Persist a sensor reading after verifying the patient exists."""
    if not patient_exists(db, payload.patient_id):
        raise PatientNotFoundError(f"Patient '{payload.patient_id}' not found")

    record = SensorData(
        patient_id=payload.patient_id,
        timestamp=payload.timestamp,
        heart_rate=payload.heart_rate,
        spo2=payload.spo2,
        accel_x=payload.accel_x,
        accel_y=payload.accel_y,
        accel_z=payload.accel_z,
        gyro_x=payload.gyro_x,
        gyro_y=payload.gyro_y,
        gyro_z=payload.gyro_z,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_sensor_records(
    db: Session,
    *,
    patient_id: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int | None = None,
) -> list[SensorData]:
    """Retrieve sensor records with optional filters, ordered chronologically."""
    settings = get_settings()
    effective_limit = limit if limit is not None else settings.sensor_query_default_limit
    effective_limit = min(max(effective_limit, 1), settings.sensor_query_max_limit)

    query: Select[tuple[SensorData]] = select(SensorData)

    if patient_id is not None:
        query = query.where(SensorData.patient_id == patient_id)
    if start_time is not None:
        query = query.where(SensorData.timestamp >= start_time)
    if end_time is not None:
        query = query.where(SensorData.timestamp <= end_time)

    query = query.order_by(SensorData.timestamp.asc()).limit(effective_limit)
    return list(db.scalars(query).all())
