"""Tests for GPS location tracking and SOS/Fall emergency alerts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token
from app.services.auth_service import create_user


def _device_headers(monkeypatch) -> dict[str, str]:
    monkeypatch.setenv("SENSOR_DEVICE_API_KEY", "test-device-key-123456")
    get_settings.cache_clear()
    return {"X-Device-API-Key": "test-device-key-123456"}


def _doctor_headers(db_session: Session, email: str) -> dict[str, str]:
    doc = create_user(
        db=db_session,
        email=email,
        password="TestDoctorPassword123!",
        role="doctor",
    )
    return {"Authorization": f"Bearer {create_access_token(subject=str(doc.id))}"}


def _create_patient(client: TestClient, doc_headers: dict[str, str], patient_id: str) -> None:
    res = client.post(
        "/api/patients",
        json={"patient_id": patient_id, "name": f"Patient {patient_id}", "age": 66},
        headers=doc_headers,
    )
    assert res.status_code == 201


def test_sos_single_reading_creates_critical_alert_and_stores_gps(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "gps-doc1@example.com")
    _create_patient(client, doc_headers, "GPS_P1")
    dev_headers = _device_headers(monkeypatch)

    res = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "GPS_P1",
            "timestamp": datetime(2026, 2, 10, 12, 0, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 88.0,
            "spo2": 97.0,
            "accel_x": 0.2,
            "accel_y": 0.1,
            "accel_z": 9.8,
            "gyro_x": 0.01,
            "gyro_y": 0.02,
            "gyro_z": 0.0,
            "latitude": 12.9716,
            "longitude": 77.5946,
            "event_flag": "sos",
        },
        headers=dev_headers,
    )
    assert res.status_code == 201
    assert res.json()["latitude"] == 12.9716
    assert res.json()["event_flag"] == "sos"

    alerts = client.get("/alerts/GPS_P1", headers=doc_headers).json()
    assert len(alerts) == 1
    assert alerts[0]["alert_level"] == "critical"
    assert "SOS Emergency Button" in alerts[0]["message"]

    loc = client.get("/api/sensor-data/location/GPS_P1", headers=doc_headers)
    assert loc.status_code == 200
    assert loc.json()["has_fix"] is True
    assert loc.json()["latitude"] == 12.9716
    assert "openstreetmap.org" in loc.json()["map_url"]


def test_fall_in_batch_creates_critical_alert(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "gps-doc2@example.com")
    _create_patient(client, doc_headers, "GPS_P2")
    dev_headers = _device_headers(monkeypatch)

    base = datetime(2026, 2, 10, 12, 5, 0, tzinfo=timezone.utc)
    res = client.post(
        "/api/sensor-data/batch",
        json={
            "readings": [
                {
                    "patient_id": "GPS_P2",
                    "timestamp": (base + timedelta(milliseconds=10 * i)).isoformat(),
                    "heart_rate": 95.0,
                    "spo2": 96.0,
                    "accel_x": 0.0,
                    "accel_y": 0.0,
                    "accel_z": 28.0 if i == 2 else 9.8,
                    "gyro_x": 0.0,
                    "gyro_y": 0.0,
                    "gyro_z": 0.0,
                    "latitude": 13.0827,
                    "longitude": 80.2707,
                    "event_flag": "fall" if i == 2 else "normal",
                }
                for i in range(5)
            ]
        },
        headers=dev_headers,
    )
    assert res.status_code == 201

    alerts = client.get("/alerts/GPS_P2", headers=doc_headers).json()
    assert len(alerts) == 1
    assert alerts[0]["alert_level"] == "critical"
    assert "Potential Fall Detected" in alerts[0]["message"]


def test_location_endpoint_enforces_access_and_handles_no_fix(
    client: TestClient, db_session: Session
) -> None:
    owner_headers = _doctor_headers(db_session, "gps-owner@example.com")
    other_headers = _doctor_headers(db_session, "gps-other@example.com")
    _create_patient(client, owner_headers, "GPS_P3")

    res = client.get("/api/sensor-data/location/GPS_P3", headers=owner_headers)
    assert res.status_code == 200
    assert res.json()["has_fix"] is False

    forbidden = client.get("/api/sensor-data/location/GPS_P3", headers=other_headers)
    assert forbidden.status_code == 403


def test_invalid_gps_coordinates_rejected(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "gps-doc4@example.com")
    _create_patient(client, doc_headers, "GPS_P4")
    dev_headers = _device_headers(monkeypatch)

    res = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "GPS_P4",
            "timestamp": datetime(2026, 2, 10, 12, 10, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 72.0,
            "spo2": 98.0,
            "accel_x": 0.1,
            "accel_y": 0.1,
            "accel_z": 9.8,
            "gyro_x": 0.0,
            "gyro_y": 0.0,
            "gyro_z": 0.0,
            "latitude": 95.0,
            "longitude": 200.0,
        },
        headers=dev_headers,
    )
    assert res.status_code == 422


def test_step_count_distance_and_activity_mode_round_trip(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "act-doc@example.com")
    _create_patient(client, doc_headers, "ACT_P1")
    dev_headers = _device_headers(monkeypatch)

    res = client.post(
        "/api/sensor-data/batch",
        json={
            "readings": [
                {
                    "patient_id": "ACT_P1",
                    "timestamp": datetime(2026, 2, 10, 12, 15, 0, tzinfo=timezone.utc).isoformat(),
                    "heart_rate": 104.0,
                    "spo2": 98.0,
                    "accel_x": 0.4,
                    "accel_y": 0.3,
                    "accel_z": 10.2,
                    "gyro_x": 0.1,
                    "gyro_y": 0.2,
                    "gyro_z": 0.1,
                    "step_count": 1450,
                    "distance_meters": 1044.0,
                    "activity_mode": "walking",
                }
            ]
        },
        headers=dev_headers,
    )
    assert res.status_code == 201

    records = client.get(
        "/api/sensor-data?patient_id=ACT_P1&limit=1&latest=true",
        headers=doc_headers,
    ).json()
    assert len(records) == 1
    assert records[0]["step_count"] == 1450
    assert records[0]["distance_meters"] == 1044.0
    assert records[0]["activity_mode"] == "walking"


def test_skin_temp_sleep_and_medication_tracking(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "well-doc@example.com")
    _create_patient(client, doc_headers, "WELL_P1")
    dev_headers = _device_headers(monkeypatch)

    res = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "WELL_P1",
            "timestamp": datetime(2026, 2, 10, 22, 30, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 62.0,
            "spo2": 98.0,
            "accel_x": 0.01,
            "accel_y": 0.01,
            "accel_z": 9.81,
            "gyro_x": 0.0,
            "gyro_y": 0.0,
            "gyro_z": 0.0,
            "skin_temp_c": 36.6,
            "sleep_state": "light_sleep",
            "medication_taken": True,
        },
        headers=dev_headers,
    )
    assert res.status_code == 201
    body = res.json()
    assert body["skin_temp_c"] == 36.6
    assert body["sleep_state"] == "light_sleep"
    assert body["medication_taken"] is True

    alerts = client.get("/alerts/WELL_P1", headers=doc_headers).json()
    assert len(alerts) == 1
    assert alerts[0]["alert_level"] == "info"
    assert "Medication intake logged" in alerts[0]["message"]

    bad_temp = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "WELL_P1",
            "timestamp": datetime(2026, 2, 10, 22, 31, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 62.0,
            "spo2": 98.0,
            "accel_x": 0.0,
            "accel_y": 0.0,
            "accel_z": 9.8,
            "gyro_x": 0.0,
            "gyro_y": 0.0,
            "gyro_z": 0.0,
            "skin_temp_c": 99.0,
        },
        headers=dev_headers,
    )
    assert bad_temp.status_code == 422
