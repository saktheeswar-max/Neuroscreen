"""Tests for secured sensor data API endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import create_access_token
from app.services.auth_service import create_user


TEST_DEVICE_KEY = "test-sensor-device-key"


@pytest.fixture(autouse=True)
def configure_test_device_key(monkeypatch):
    """Use a predictable test-only device key."""
    monkeypatch.setattr(
        get_settings(),
        "sensor_device_api_key",
        TEST_DEVICE_KEY,
    )


def _device_headers() -> dict:
    return {"X-Device-API-Key": TEST_DEVICE_KEY}


def _doctor_headers(db_session, email="sensor-test-doctor@example.com") -> dict:
    """Create a test doctor and return authenticated headers."""
    doctor = create_user(
        db_session,
        email=email,
        password="SensorTestDoctor123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doctor.id))
    return {"Authorization": f"Bearer {token}"}


def _patient_headers(db_session, patient_id: str) -> dict:
    """Create a patient login and return authenticated headers."""
    patient = create_user(
        db_session,
        email=f"{patient_id.lower()}-sensor@example.com",
        password="SensorTestPatient123!",
        role="patient",
        patient_id=patient_id,
    )
    token = create_access_token(subject=str(patient.id))
    return {"Authorization": f"Bearer {token}"}


def _create_demo_patient(
    client: TestClient,
    headers: dict,
    patient_id: str = "P001",
) -> None:
    response = client.post(
        "/api/patients",
        json={
            "patient_id": patient_id,
            "name": "Demo Patient",
            "age": 25,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text


def _sample_sensor_payload(
    patient_id: str = "P001",
    timestamp: str = "2026-08-16T12:00:00Z",
) -> dict:
    return {
        "patient_id": patient_id,
        "timestamp": timestamp,
        "heart_rate": 78,
        "spo2": 97,
        "accel_x": 0.12,
        "accel_y": 0.34,
        "accel_z": 9.81,
        "gyro_x": 0.05,
        "gyro_y": 0.02,
        "gyro_z": 0.01,
    }


def _ingest_sensor_record(
    client: TestClient,
    patient_id: str,
    timestamp: str = "2026-08-16T12:00:00Z",
):
    return client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(patient_id, timestamp),
        headers=_device_headers(),
    )


# ---------------------------------------------------------------------
# Device authentication tests
# ---------------------------------------------------------------------


def test_sensor_ingestion_requires_device_key(client: TestClient, db_session):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers)

    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(),
    )

    assert response.status_code == 401


def test_sensor_ingestion_rejects_wrong_device_key(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers)

    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(),
        headers={"X-Device-API-Key": "incorrect-key"},
    )

    assert response.status_code == 401


def test_sensor_ingestion_rejects_missing_server_configuration(
    client: TestClient,
    db_session,
    monkeypatch,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers)

    monkeypatch.setattr(
        get_settings(),
        "sensor_device_api_key",
        "",
    )

    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(),
        headers=_device_headers(),
    )

    assert response.status_code == 503


def test_create_sensor_record_successfully(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers)

    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(),
        headers=_device_headers(),
    )

    assert response.status_code == 201

    payload = response.json()
    assert payload["patient_id"] == "P001"
    assert payload["heart_rate"] == 78
    assert payload["spo2"] == 97
    assert payload["id"] >= 1


# ---------------------------------------------------------------------
# Sensor retrieval authentication and authorization tests
# ---------------------------------------------------------------------


def test_sensor_retrieval_requires_jwt(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers)

    response = client.get("/api/sensor-data?patient_id=P001")

    assert response.status_code == 401


def test_patient_can_retrieve_own_sensor_records(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P050")

    _ingest_sensor_record(client, "P050")

    patient_headers = _patient_headers(db_session, "P050")

    response = client.get(
        "/api/sensor-data?patient_id=P050",
        headers=patient_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_patient_cannot_retrieve_another_patients_records(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P051")
    _create_demo_patient(client, doctor_headers, "P052")

    _ingest_sensor_record(client, "P052")

    patient_headers = _patient_headers(db_session, "P051")

    response = client.get(
        "/api/sensor-data?patient_id=P052",
        headers=patient_headers,
    )

    assert response.status_code == 403


def test_assigned_doctor_can_retrieve_patient_records(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P053")

    _ingest_sensor_record(client, "P053")

    response = client.get(
        "/api/sensor-data?patient_id=P053",
        headers=doctor_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_unassigned_doctor_cannot_retrieve_patient_records(
    client: TestClient,
    db_session,
):
    assigned_doctor_headers = _doctor_headers(
        db_session,
        "assigned-doctor@example.com",
    )
    _create_demo_patient(
        client,
        assigned_doctor_headers,
        "P054",
    )

    _ingest_sensor_record(client, "P054")

    unassigned_doctor_headers = _doctor_headers(
        db_session,
        "unassigned-doctor@example.com",
    )

    response = client.get(
        "/api/sensor-data?patient_id=P054",
        headers=unassigned_doctor_headers,
    )

    assert response.status_code == 403


def test_sensor_retrieval_requires_patient_id(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)

    response = client.get(
        "/api/sensor-data",
        headers=doctor_headers,
    )

    assert response.status_code == 422


# ---------------------------------------------------------------------
# Existing sensor API validation and filtering tests
# ---------------------------------------------------------------------


def test_retrieve_sensor_records(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P010")

    first = _ingest_sensor_record(
        client,
        "P010",
        "2026-08-16T12:00:00Z",
    )
    second = _ingest_sensor_record(
        client,
        "P010",
        "2026-08-16T12:01:00Z",
    )

    assert first.status_code == 201
    assert second.status_code == 201

    response = client.get(
        "/api/sensor-data?patient_id=P010",
        headers=doctor_headers,
    )

    assert response.status_code == 200

    records = response.json()
    assert len(records) == 2
    assert records[0]["timestamp"] <= records[1]["timestamp"]


def test_invalid_sensor_payload_rejected(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P011")

    payload = _sample_sensor_payload("P011")
    payload["heart_rate"] = "not-a-number"

    response = client.post(
        "/api/sensor-data",
        json=payload,
        headers=_device_headers(),
    )

    assert response.status_code == 422


def test_unknown_patient_rejected(client: TestClient):
    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload("MISSING"),
        headers=_device_headers(),
    )

    assert response.status_code == 404


def test_patient_filtering_works(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)

    _create_demo_patient(client, doctor_headers, "P020")
    _create_demo_patient(client, doctor_headers, "P021")

    first = _ingest_sensor_record(client, "P020")
    second = _ingest_sensor_record(client, "P021")

    assert first.status_code == 201
    assert second.status_code == 201

    response = client.get(
        "/api/sensor-data?patient_id=P020",
        headers=doctor_headers,
    )

    assert response.status_code == 200

    records = response.json()
    assert len(records) == 1
    assert records[0]["patient_id"] == "P020"


def test_limit_parameter_works(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P030")

    for minute in range(5):
        timestamp = f"2026-08-16T12:0{minute}:00Z"
        result = _ingest_sensor_record(
            client,
            "P030",
            timestamp,
        )
        assert result.status_code == 201

    response = client.get(
        "/api/sensor-data?patient_id=P030&limit=2",
        headers=doctor_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_time_filtering_works(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session)
    _create_demo_patient(client, doctor_headers, "P040")

    timestamps = [
        "2026-08-16T10:00:00Z",
        "2026-08-16T11:00:00Z",
        "2026-08-16T12:00:00Z",
    ]

    for timestamp in timestamps:
        result = _ingest_sensor_record(
            client,
            "P040",
            timestamp,
        )
        assert result.status_code == 201

    start = "2026-08-16T10:30:00Z"
    end = "2026-08-16T11:30:00Z"

    response = client.get(
        f"/api/sensor-data?patient_id=P040"
        f"&start_time={start}"
        f"&end_time={end}",
        headers=doctor_headers,
    )

    assert response.status_code == 200

    records = response.json()
    assert len(records) == 1
    assert records[0]["timestamp"].startswith(
        "2026-08-16T11:00:00"
    )


def test_latest_sensor_query_returns_newest_records_chronologically(
    client: TestClient,
    db_session,
):
    doctor_headers = _doctor_headers(db_session, "latest-sensor-doc@example.com")
    _create_demo_patient(client, doctor_headers, "P-LATEST")

    for minute in range(5):
        timestamp = f"2026-08-16T12:0{minute}:00Z"
        result = _ingest_sensor_record(client, "P-LATEST", timestamp)
        assert result.status_code == 201

    oldest_res = client.get(
        "/api/sensor-data?patient_id=P-LATEST&limit=2",
        headers=doctor_headers,
    )
    assert oldest_res.status_code == 200
    assert [r["timestamp"][:19] for r in oldest_res.json()] == [
        "2026-08-16T12:00:00",
        "2026-08-16T12:01:00",
    ]

    latest_res = client.get(
        "/api/sensor-data?patient_id=P-LATEST&limit=2&latest=true",
        headers=doctor_headers,
    )
    assert latest_res.status_code == 200
    assert [r["timestamp"][:19] for r in latest_res.json()] == [
        "2026-08-16T12:03:00",
        "2026-08-16T12:04:00",
    ]
