import numpy as np

"""Sensor data persistence and query operations."""

from datetime import datetime
import math

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import AlertLevel, Patient, ScreeningAlert, SensorData
from app.database.schemas import SensorBatchCreate, SensorDataCreate
from app.services.exceptions import PatientNotFoundError
from app.services.notification_service import notify_caregiver
from app.services.patient_service import patient_exists

EMERGENCY_EVENT_FLAGS = {"sos", "fall"}


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _check_geofence_and_alert(
    db: Session,
    *,
    patient_id: str,
    latitude: float | None,
    longitude: float | None,
) -> None:
    """Generate a geofence breach alert if patient GPS leaves configured safe zone."""
    if latitude is None or longitude is None:
        return
    patient = db.get(Patient, patient_id)
    if (
        patient is None
        or patient.geofence_lat is None
        or patient.geofence_lon is None
        or patient.geofence_radius_m is None
    ):
        return

    dist_m = _haversine_meters(
        patient.geofence_lat, patient.geofence_lon, latitude, longitude
    )
    if dist_m > patient.geofence_radius_m:
        msg = (
            f"Geofence Alert: Patient {patient_id} is {dist_m:.0f} m from safe zone "
            f"(limit {patient.geofence_radius_m:.0f} m) at ({latitude:.5f}, {longitude:.5f})."
        )
        db.add(
            ScreeningAlert(
                patient_id=patient_id,
                alert_level=AlertLevel.warning,
                message=msg,
            )
        )
        db.commit()
        notify_caregiver("NeuroScreen Geofence Alert", msg)


def _maybe_create_emergency_alert(
    db: Session,
    *,
    patient_id: str,
    event_flag: str | None,
    latitude: float | None,
    longitude: float | None,
) -> None:
    """Create a critical ScreeningAlert immediately on SOS or Fall detection."""
    if not event_flag:
        return
    normalized = event_flag.strip().lower()
    if normalized not in EMERGENCY_EVENT_FLAGS:
        return

    loc_note = (
        f" Last GPS: ({latitude:.5f}, {longitude:.5f})."
        if latitude is not None and longitude is not None
        else " GPS fix pending."
    )
    label = "SOS Emergency Button" if normalized == "sos" else "Potential Fall Detected"
    msg = f"{label} on wearable wristband for patient {patient_id}.{loc_note}"
    alert = ScreeningAlert(
        patient_id=patient_id,
        alert_level=AlertLevel.critical,
        message=msg,
    )
    db.add(alert)
    db.commit()
    notify_caregiver(f"NeuroScreen {label}", msg)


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
        latitude=payload.latitude,
        longitude=payload.longitude,
        event_flag=payload.event_flag,
        step_count=payload.step_count,
        distance_meters=payload.distance_meters,
        activity_mode=payload.activity_mode,
        skin_temp_c=payload.skin_temp_c,
        sleep_state=payload.sleep_state,
        medication_taken=payload.medication_taken,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    _maybe_create_emergency_alert(
        db,
        patient_id=payload.patient_id,
        event_flag=payload.event_flag,
        latitude=payload.latitude,
        longitude=payload.longitude,
    )
    _check_geofence_and_alert(
        db,
        patient_id=payload.patient_id,
        latitude=payload.latitude,
        longitude=payload.longitude,
    )
    if payload.medication_taken:
        db.add(
            ScreeningAlert(
                patient_id=payload.patient_id,
                alert_level=AlertLevel.info,
                message=f"Medication intake logged on wearable for patient {payload.patient_id} (ON/OFF tracking).",
            )
        )
        db.commit()
    return record


def create_sensor_batch(db: Session, payload: SensorBatchCreate) -> dict[str, object]:
    """Persist a batch of sensor readings after verifying all patient IDs exist."""
    patient_ids = sorted({item.patient_id for item in payload.readings})
    for pid in patient_ids:
        if not patient_exists(db, pid):
            raise PatientNotFoundError(f"Patient '{pid}' not found")

    records = [
        SensorData(
            patient_id=item.patient_id,
            timestamp=item.timestamp,
            heart_rate=item.heart_rate,
            spo2=item.spo2,
            accel_x=item.accel_x,
            accel_y=item.accel_y,
            accel_z=item.accel_z,
            gyro_x=item.gyro_x,
            gyro_y=item.gyro_y,
            gyro_z=item.gyro_z,
            latitude=item.latitude,
            longitude=item.longitude,
            event_flag=item.event_flag,
            step_count=item.step_count,
            distance_meters=item.distance_meters,
            activity_mode=item.activity_mode,
            skin_temp_c=item.skin_temp_c,
            sleep_state=item.sleep_state,
            medication_taken=item.medication_taken,
        )
        for item in payload.readings
    ]
    db.add_all(records)
    db.commit()

    # Emit one emergency alert per patient if any reading in the batch flagged SOS/Fall.
    for pid in patient_ids:
        emergency_items = [
            item
            for item in payload.readings
            if item.patient_id == pid
            and item.event_flag
            and item.event_flag.strip().lower() in EMERGENCY_EVENT_FLAGS
        ]
        if emergency_items:
            last_em = emergency_items[-1]
            _maybe_create_emergency_alert(
                db,
                patient_id=pid,
                event_flag=last_em.event_flag,
                latitude=last_em.latitude,
                longitude=last_em.longitude,
            )
        if any(item.patient_id == pid and item.medication_taken for item in payload.readings):
            db.add(
                ScreeningAlert(
                    patient_id=pid,
                    alert_level=AlertLevel.info,
                    message=f"Medication intake logged on wearable for patient {pid} (ON/OFF tracking).",
                )
            )
            db.commit()
        gps_items = [
            item
            for item in payload.readings
            if item.patient_id == pid
            and item.latitude is not None
            and item.longitude is not None
        ]
        if gps_items:
            _check_geofence_and_alert(
                db,
                patient_id=pid,
                latitude=gps_items[-1].latitude,
                longitude=gps_items[-1].longitude,
            )

    latest_ts = max(item.timestamp for item in payload.readings)
    return {
        "inserted_count": len(records),
        "patient_ids": patient_ids,
        "latest_timestamp": latest_ts,
    }


def get_latest_patient_location(db: Session, patient_id: str) -> dict[str, object]:
    """Return the latest recorded GPS fix for a patient."""
    cleaned_id = patient_id.strip()
    if not patient_exists(db, cleaned_id):
        raise PatientNotFoundError(f"Patient '{cleaned_id}' not found")

    query = (
        select(SensorData)
        .where(
            SensorData.patient_id == cleaned_id,
            SensorData.latitude.is_not(None),
            SensorData.longitude.is_not(None),
        )
        .order_by(SensorData.timestamp.desc(), SensorData.id.desc())
        .limit(1)
    )
    record = db.scalar(query)
    if record is None:
        return {
            "patient_id": cleaned_id,
            "has_fix": False,
            "latitude": None,
            "longitude": None,
            "event_flag": None,
            "timestamp": None,
            "map_url": None,
        }

    return {
        "patient_id": cleaned_id,
        "has_fix": True,
        "latitude": record.latitude,
        "longitude": record.longitude,
        "event_flag": record.event_flag,
        "timestamp": record.timestamp,
        "map_url": f"https://www.openstreetmap.org/?mlat={record.latitude}&mlon={record.longitude}#map=16/{record.latitude}/{record.longitude}",
    }


def get_sensor_records(
    db: Session,
    *,
    patient_id: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int | None = None,
    latest: bool = False,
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

    if latest:
        query = query.order_by(
            SensorData.timestamp.desc(),
            SensorData.id.desc(),
        ).limit(effective_limit)
        records = list(db.scalars(query).all())
        records.reverse()
        return records

    query = query.order_by(SensorData.timestamp.asc(), SensorData.id.asc()).limit(effective_limit)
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
