"""End-to-end integration test for patient and sensor data pipeline."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import create_access_token
from app.services.auth_service import create_user


TEST_DEVICE_KEY = "test-sensor-device-key"


@pytest.fixture(autouse=True)
def configure_test_device_key(monkeypatch):
    """Use a test-only sensor device API key."""
    monkeypatch.setattr(
        get_settings(),
        "sensor_device_api_key",
        TEST_DEVICE_KEY,
    )


def test_patient_sensor_pipeline(client: TestClient, db_session) -> None:
    """Create patient, ingest sensor data, store in SQLite, and retrieve values."""

    doctor = create_user(
        db_session,
        email="integration-doctor@example.com",
        password="IntegrationDoctor123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doctor.id))
    doctor_headers = {"Authorization": f"Bearer {token}"}

    patient_payload = {
        "patient_id": "INT001",
        "name": "Integration Demo Patient",
        "age": 28,
    }

    create_response = client.post(
        "/api/patients",
        json=patient_payload,
        headers=doctor_headers,
    )
    assert create_response.status_code == 201

    sensor_payload = {
        "patient_id": "INT001",
        "timestamp": "2026-08-16T14:30:00Z",
        "heart_rate": 82,
        "spo2": 98,
        "accel_x": 0.1,
        "accel_y": 0.2,
        "accel_z": 9.7,
        "gyro_x": 0.03,
        "gyro_y": 0.04,
        "gyro_z": 0.02,
    }

    device_headers = {
        "X-Device-API-Key": TEST_DEVICE_KEY,
    }

    ingest_response = client.post(
        "/api/sensor-data",
        json=sensor_payload,
        headers=device_headers,
    )
    assert ingest_response.status_code == 201

    stored = ingest_response.json()
    assert stored["patient_id"] == sensor_payload["patient_id"]
    assert stored["heart_rate"] == sensor_payload["heart_rate"]
    assert stored["accel_z"] == sensor_payload["accel_z"]

    list_response = client.get(
        "/api/sensor-data?patient_id=INT001",
        headers=doctor_headers,
    )
    assert list_response.status_code == 200

    records = list_response.json()
    assert len(records) == 1
    assert records[0]["spo2"] == sensor_payload["spo2"]
    assert records[0]["gyro_z"] == sensor_payload["gyro_z"]

    patient_response = client.get(
        "/api/patients/INT001",
        headers=doctor_headers,
    )
    assert patient_response.status_code == 200
    assert patient_response.json()["name"] == patient_payload["name"]
