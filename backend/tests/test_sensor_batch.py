"""Tests for batch sensor ingestion endpoint (POST /api/sensor-data/batch)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token
from app.services.auth_service import create_user
from app.services.inference_pipeline_service import check_window_readiness


def _device_headers(monkeypatch) -> dict[str, str]:
    monkeypatch.setenv("SENSOR_DEVICE_API_KEY", "test-device-key-123456")
    get_settings.cache_clear()
    return {"X-Device-API-Key": "test-device-key-123456"}


def _create_patient(client: TestClient, db_session: Session, patient_id: str) -> None:
    doc = create_user(
        db=db_session,
        email=f"batch-{patient_id.lower()}@example.com",
        password="TestDoctorPassword123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doc.id))
    res = client.post(
        "/api/patients",
        json={"patient_id": patient_id, "name": f"Batch {patient_id}", "age": 55},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 201


def _sample_payload(patient_id: str, count: int) -> dict:
    base = datetime(2026, 2, 1, 9, 0, 0, tzinfo=timezone.utc)
    return {
        "readings": [
            {
                "patient_id": patient_id,
                "timestamp": (base + timedelta(milliseconds=10 * i)).isoformat(),
                "heart_rate": 72.0,
                "spo2": 98.0,
                "accel_x": 0.1,
                "accel_y": -0.05,
                "accel_z": 9.81,
                "gyro_x": 0.01,
                "gyro_y": 0.02,
                "gyro_z": -0.01,
            }
            for i in range(count)
        ]
    }


def test_batch_ingestion_requires_device_key(client: TestClient) -> None:
    res = client.post("/api/sensor-data/batch", json=_sample_payload("B001", 5))
    assert res.status_code in (401, 503)


def test_batch_ingestion_stores_512_samples_and_makes_window_ready(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    headers = _device_headers(monkeypatch)
    _create_patient(client, db_session, "BATCH_P1")

    res = client.post(
        "/api/sensor-data/batch",
        json=_sample_payload("BATCH_P1", 512),
        headers=headers,
    )
    assert res.status_code == 201
    body = res.json()
    assert body["inserted_count"] == 512
    assert body["patient_ids"] == ["BATCH_P1"]

    readiness = check_window_readiness(db_session, "BATCH_P1")
    assert readiness["window_ready"] is True
    assert readiness["samples_count"] == 512


def test_batch_ingestion_rejects_unknown_patient(
    client: TestClient, monkeypatch
) -> None:
    headers = _device_headers(monkeypatch)
    res = client.post(
        "/api/sensor-data/batch",
        json=_sample_payload("UNKNOWN_999", 5),
        headers=headers,
    )
    assert res.status_code == 404


def test_batch_ingestion_rejects_empty_readings(
    client: TestClient, monkeypatch
) -> None:
    headers = _device_headers(monkeypatch)
    res = client.post(
        "/api/sensor-data/batch",
        json={"readings": []},
        headers=headers,
    )
    assert res.status_code == 422
