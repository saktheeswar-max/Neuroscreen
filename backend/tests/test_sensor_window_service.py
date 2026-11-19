"""Tests for extracting the latest fixed-size sensor window."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from app.database.models import Patient, SensorData
from app.services.exceptions import PatientNotFoundError
from app.services.sensor_service import get_latest_sensor_window


PATIENT_ID = "WINDOW_TEST_001"
SAMPLE_RATE = 100.0
WINDOW_SIZE = 512


@pytest.fixture
def sensor_patient(db_session):
    patient = Patient(
        patient_id=PATIENT_ID,
        name="Sensor Window Test",
        age=45,
    )
    db_session.add(patient)
    db_session.flush()
    return patient


def add_sensor_records(db_session, count, *, start_time=None, interval=0.01):
    """Insert deterministic six-channel sensor readings."""
    if start_time is None:
        start_time = datetime(2026, 1, 1, 12, 0, 0)

    records = []

    for index in range(count):
        timestamp = start_time + timedelta(seconds=index * interval)

        records.append(
            SensorData(
                patient_id=PATIENT_ID,
                timestamp=timestamp,
                heart_rate=70.0,
                spo2=98.0,
                accel_x=float(index),
                accel_y=float(index + 1000),
                accel_z=float(index + 2000),
                gyro_x=float(index + 3000),
                gyro_y=float(index + 4000),
                gyro_z=float(index + 5000),
            )
        )

    db_session.add_all(records)
    db_session.flush()
    return records


def test_extracts_exactly_512_samples(db_session, sensor_patient):
    add_sensor_records(db_session, WINDOW_SIZE)

    window = get_latest_sensor_window(
        db_session,
        PATIENT_ID,
        window_size=WINDOW_SIZE,
        sample_rate=SAMPLE_RATE,
    )

    assert window.shape == (WINDOW_SIZE, 6)
    assert np.isfinite(window).all()


def test_selects_newest_512_samples(db_session, sensor_patient):
    add_sensor_records(db_session, 600)

    window = get_latest_sensor_window(
        db_session,
        PATIENT_ID,
        window_size=WINDOW_SIZE,
        sample_rate=SAMPLE_RATE,
    )

    assert window.shape == (WINDOW_SIZE, 6)

    # The newest 512 records should have indices 88 through 599.
    np.testing.assert_array_equal(
        window[:, 0],
        np.arange(88, 600, dtype=np.float64),
    )


def test_returns_channels_in_expected_order(db_session, sensor_patient):
    add_sensor_records(db_session, WINDOW_SIZE)

    window = get_latest_sensor_window(
        db_session,
        PATIENT_ID,
        window_size=WINDOW_SIZE,
        sample_rate=SAMPLE_RATE,
    )

    expected_first_row = np.array(
        [0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0]
    )

    np.testing.assert_array_equal(window[0], expected_first_row)


def test_rejects_fewer_than_512_samples(db_session, sensor_patient):
    add_sensor_records(db_session, WINDOW_SIZE - 1)

    with pytest.raises(ValueError):
        get_latest_sensor_window(
            db_session,
            PATIENT_ID,
            window_size=WINDOW_SIZE,
            sample_rate=SAMPLE_RATE,
        )


def test_rejects_duplicate_timestamps(db_session, sensor_patient):
    start = datetime(2026, 1, 1, 12, 0, 0)
    add_sensor_records(db_session, WINDOW_SIZE, start_time=start)

    duplicate = SensorData(
        patient_id=PATIENT_ID,
        timestamp=start + timedelta(seconds=0.5),
        heart_rate=70.0,
        spo2=98.0,
        accel_x=1.0,
        accel_y=2.0,
        accel_z=3.0,
        gyro_x=4.0,
        gyro_y=5.0,
        gyro_z=6.0,
    )
    db_session.add(duplicate)
    db_session.flush()

    with pytest.raises(ValueError):
        get_latest_sensor_window(
            db_session,
            PATIENT_ID,
            window_size=WINDOW_SIZE,
            sample_rate=SAMPLE_RATE,
        )


def test_rejects_irregular_sampling_interval(db_session, sensor_patient):
    start = datetime(2026, 1, 1, 12, 0, 0)
    records = []

    for index in range(WINDOW_SIZE):
        interval = 0.02 if index >= 300 else 0.01
        elapsed = index * 0.01
        if index >= 300:
            elapsed += 0.01

        records.append(
            SensorData(
                patient_id=PATIENT_ID,
                timestamp=start + timedelta(seconds=elapsed),
                heart_rate=70.0,
                spo2=98.0,
                accel_x=float(index),
                accel_y=float(index),
                accel_z=float(index),
                gyro_x=float(index),
                gyro_y=float(index),
                gyro_z=float(index),
            )
        )

    db_session.add_all(records)
    db_session.flush()

    with pytest.raises(ValueError):
        get_latest_sensor_window(
            db_session,
            PATIENT_ID,
            window_size=WINDOW_SIZE,
            sample_rate=SAMPLE_RATE,
        )


def test_rejects_unknown_patient(db_session):
    with pytest.raises(PatientNotFoundError):
        get_latest_sensor_window(
            db_session,
            "UNKNOWN_WINDOW_PATIENT",
            window_size=WINDOW_SIZE,
            sample_rate=SAMPLE_RATE,
        )


