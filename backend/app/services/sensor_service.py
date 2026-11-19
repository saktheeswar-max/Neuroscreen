import numpy as np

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

def get_latest_sensor_window(
    db: Session,
    patient_id: str,
    *,
    window_size: int = 512,
    sample_rate: float = 100.0,
    interval_tolerance: float = 0.20,
) -> np.ndarray:
    """
    Retrieve and validate the latest chronological IMU window.

    Returns:
        float64 NumPy array with shape (window_size, 6).

    Channel order:
        accel_x, accel_y, accel_z,
        gyro_x, gyro_y, gyro_z

    Sampling validation:
        Expected interval is 1 / sample_rate.
        interval_tolerance=0.20 allows intervals from
        80% to 120% of the expected interval.
    """

    if not patient_id or not patient_id.strip():
        raise ValueError("patient_id must not be empty")

    if window_size <= 0:
        raise ValueError("window_size must be positive")

    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and positive")

    if (
        not np.isfinite(interval_tolerance)
        or not 0.0 <= interval_tolerance < 1.0
    ):
        raise ValueError(
            "interval_tolerance must be between 0 and 1"
        )

    cleaned_patient_id = patient_id.strip()

    if not patient_exists(db, cleaned_patient_id):
        raise PatientNotFoundError(
            f"Patient '{cleaned_patient_id}' not found"
        )

    # Select the newest IDs first, then return those records
    # in chronological order for signal processing.
    latest_ids = (
        select(SensorData.id)
        .where(SensorData.patient_id == cleaned_patient_id)
        .order_by(
            SensorData.timestamp.desc(),
            SensorData.id.desc(),
        )
        .limit(window_size)
    )

    query = (
        select(SensorData)
        .where(SensorData.id.in_(latest_ids))
        .order_by(
            SensorData.timestamp.asc(),
            SensorData.id.asc(),
        )
    )

    records = list(db.scalars(query).all())

    if len(records) < window_size:
        raise ValueError(
            f"Insufficient sensor data: received {len(records)} "
            f"of the required {window_size} samples"
        )

    if len(records) != window_size:
        raise ValueError(
            f"Expected exactly {window_size} sensor samples"
        )

    timestamps = [record.timestamp for record in records]

    intervals = np.array(
        [
            (timestamps[index] - timestamps[index - 1]).total_seconds()
            for index in range(1, len(timestamps))
        ],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(intervals)):
        raise ValueError("Sensor timestamps contain invalid intervals")

    if np.any(intervals <= 0):
        raise ValueError(
            "Sensor timestamps must be strictly increasing; "
            "duplicate or out-of-order timestamps detected"
        )

    expected_interval = 1.0 / sample_rate
    minimum_interval = expected_interval * (1.0 - interval_tolerance)
    maximum_interval = expected_interval * (1.0 + interval_tolerance)

    invalid_intervals = (
        (intervals < minimum_interval)
        | (intervals > maximum_interval)
    )

    if np.any(invalid_intervals):
        bad_interval = float(intervals[np.where(invalid_intervals)[0][0]])

        raise ValueError(
            "Irregular sensor sampling detected. "
            f"Expected approximately {expected_interval:.4f} seconds "
            f"between readings, but found {bad_interval:.6f} seconds. "
            "Expected interval range: "
            f"{minimum_interval:.4f}-{maximum_interval:.4f} seconds."
        )

    channel_names = (
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
    )

    sensor_window = np.array(
        [
            [getattr(record, channel) for channel in channel_names]
            for record in records
        ],
        dtype=np.float64,
    )

    if sensor_window.shape != (window_size, 6):
        raise ValueError(
            f"Invalid sensor window shape: {sensor_window.shape}"
        )

    if not np.all(np.isfinite(sensor_window)):
        raise ValueError(
            "Sensor window contains NaN or infinite values"
        )

    return sensor_window


