"""Tests for Signal Quality Index (SQI), XAI features, and Home Geofence alerts."""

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
        json={"patient_id": patient_id, "name": f"Patient {patient_id}", "age": 64},
        headers=doc_headers,
    )
    assert res.status_code == 201


def test_inference_status_returns_sqi_and_xai_features(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "sqi-doc@example.com")
    _create_patient(client, doc_headers, "SQI_P1")
    dev_headers = _device_headers(monkeypatch)

    import math

    base = datetime(2026, 2, 15, 10, 0, 0, tzinfo=timezone.utc)
    # 5 Hz sinusoidal tremor signal at 100 Hz
    readings = [
        {
            "patient_id": "SQI_P1",
            "timestamp": (base + timedelta(milliseconds=10 * i)).isoformat(),
            "heart_rate": 74.0,
            "spo2": 98.0,
            "accel_x": 0.5 * math.sin(2 * math.pi * 5.0 * (i / 100.0)),
            "accel_y": 0.2 * math.cos(2 * math.pi * 5.0 * (i / 100.0)),
            "accel_z": 9.81 + 0.1 * math.sin(2 * math.pi * 5.0 * (i / 100.0)),
            "gyro_x": 0.4 * math.sin(2 * math.pi * 5.0 * (i / 100.0)),
            "gyro_y": 0.8 * math.sin(2 * math.pi * 5.0 * (i / 100.0)),
            "gyro_z": 0.1 * math.cos(2 * math.pi * 5.0 * (i / 100.0)),
        }
        for i in range(512)
    ]
    res = client.post("/api/sensor-data/batch", json={"readings": readings}, headers=dev_headers)
    assert res.status_code == 201

    status_res = client.get("/inference/status/SQI_P1", headers=doc_headers)
    assert status_res.status_code == 200
    body = status_res.json()
    assert body["signal_quality_score"] >= 90
    assert body["signal_quality_label"] == "Good"
    assert len(body["xai_top_features"]) == 3
    assert body["xai_top_features"][0]["band"] == "low"


def test_geofence_configuration_and_breach_alert(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    doc_headers = _doctor_headers(db_session, "geo-doc@example.com")
    _create_patient(client, doc_headers, "GEO_P1")
    dev_headers = _device_headers(monkeypatch)

    # Set home safe zone (Bengaluru) with 200m radius
    put_res = client.put(
        "/api/patients/GEO_P1/geofence",
        json={"latitude": 12.9716, "longitude": 77.5946, "radius_meters": 200.0},
        headers=doc_headers,
    )
    assert put_res.status_code == 200
    assert put_res.json()["configured"] is True

    # Reading inside safe zone -> no geofence alert
    inside_res = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "GEO_P1",
            "timestamp": datetime(2026, 2, 15, 11, 0, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 74.0,
            "spo2": 98.0,
            "accel_x": 0.1,
            "accel_y": 0.1,
            "accel_z": 9.8,
            "gyro_x": 0.0,
            "gyro_y": 0.0,
            "gyro_z": 0.0,
            "latitude": 12.9718,
            "longitude": 77.5947,
        },
        headers=dev_headers,
    )
    assert inside_res.status_code == 201
    assert client.get("/alerts/GEO_P1", headers=doc_headers).json() == []

    # Reading ~1.5 km away -> triggers Geofence Alert
    outside_res = client.post(
        "/api/sensor-data",
        json={
            "patient_id": "GEO_P1",
            "timestamp": datetime(2026, 2, 15, 11, 5, 0, tzinfo=timezone.utc).isoformat(),
            "heart_rate": 78.0,
            "spo2": 98.0,
            "accel_x": 0.1,
            "accel_y": 0.1,
            "accel_z": 9.8,
            "gyro_x": 0.0,
            "gyro_y": 0.0,
            "gyro_z": 0.0,
            "latitude": 12.9850,
            "longitude": 77.6050,
        },
        headers=dev_headers,
    )
    assert outside_res.status_code == 201
    alerts = client.get("/alerts/GEO_P1", headers=doc_headers).json()
    assert len(alerts) == 1
    assert alerts[0]["alert_level"] == "warning"
    assert "Geofence Alert" in alerts[0]["message"]


def test_patient_companion_medication_and_sos_endpoints(
    client: TestClient, db_session: Session
) -> None:
    doc_headers = _doctor_headers(db_session, "comp-doc@example.com")
    _create_patient(client, doc_headers, "COMP_P1")
    pat_user = create_user(
        db=db_session,
        email="comp-pat@example.com",
        password="TestPatientPassword123!",
        role="patient",
        patient_id="COMP_P1",
    )
    pat_headers = {"Authorization": f"Bearer {create_access_token(subject=str(pat_user.id))}"}

    med_res = client.post("/api/patients/COMP_P1/medication", headers=pat_headers)
    assert med_res.status_code == 201
    assert med_res.json()["alert_level"] == "info"

    sos_res = client.post(
        "/api/patients/COMP_P1/sos",
        json={"latitude": 12.9716, "longitude": 77.5946},
        headers=pat_headers,
    )
    assert sos_res.status_code == 201
    assert sos_res.json()["alert_level"] == "critical"
    assert "12.97160" in sos_res.json()["message"]
