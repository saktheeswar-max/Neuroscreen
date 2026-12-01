"""Tests for Phase 6 automated cloud inference, alerts, and API routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token
from app.database.models import Patient, SensorData
from app.services.auth_service import create_user
from app.services.inference_pipeline_service import (
    check_window_readiness,
    run_automated_inference,
)
from app.services.prediction_service import prediction_service
from app.services.xgboost_prediction_service import (
    CLASS_NAMES,
    xgboost_prediction_service,
)


def _create_doctor_headers(db_session: Session, email: str) -> dict[str, str]:
    user = create_user(
        db=db_session,
        email=email,
        password="TestDoctorPassword123!",
        role="doctor",
    )
    return {"Authorization": f"Bearer {create_access_token(subject=str(user.id))}"}


def _create_patient_headers(
    db_session: Session, patient_id: str, email: str
) -> dict[str, str]:
    user = create_user(
        db=db_session,
        email=email,
        password="TestPatientPassword123!",
        role="patient",
        patient_id=patient_id,
    )
    return {"Authorization": f"Bearer {create_access_token(subject=str(user.id))}"}


def _seed_patient_and_samples(
    client: TestClient,
    doctor_headers: dict[str, str],
    db_session: Session,
    patient_id: str,
    count: int = 512,
) -> None:
    res = client.post(
        "/api/patients",
        json={"patient_id": patient_id, "name": f"Patient {patient_id}", "age": 62},
        headers=doctor_headers,
    )
    assert res.status_code == 201

    base_time = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    rows = [
        SensorData(
            patient_id=patient_id,
            timestamp=base_time + timedelta(milliseconds=10 * i),
            heart_rate=74.0,
            spo2=98.0,
            accel_x=0.05 * ((i % 5) - 2),
            accel_y=0.02,
            accel_z=9.81,
            gyro_x=0.01,
            gyro_y=-0.01,
            gyro_z=0.02,
        )
        for i in range(count)
    ]
    db_session.bulk_save_objects(rows)
    db_session.commit()


def _mock_models(monkeypatch, *, cnn_label: int = 1, xgb_label: int = 1) -> None:
    monkeypatch.setattr(prediction_service, "model", object())
    monkeypatch.setattr(
        prediction_service,
        "predict",
        lambda seq: {
            "probability": 0.88 if cnn_label == 1 else 0.35,
            "predicted_label": cnn_label,
            "predicted_condition": "Parkinson's" if cnn_label == 1 else "Healthy",
            "threshold": 0.70,
            "window_size": 512,
            "channels": 6,
        },
    )

    probs = {name: 0.02 for name in CLASS_NAMES.values()}
    cond = CLASS_NAMES[xgb_label]
    probs[cond] = 0.90
    monkeypatch.setattr(xgboost_prediction_service, "model", object())
    monkeypatch.setattr(
        xgboost_prediction_service,
        "predict",
        lambda seq: {
            "predicted_label": xgb_label,
            "predicted_condition": cond,
            "class_probabilities": probs,
            "model_name": "final_pads_xgboost_v1",
            "model_version": "1.0.0",
            "window_size": 512,
            "channels": 6,
            "sampling_rate_hz": 100.0,
        },
    )


def test_window_readiness_returns_ready_for_512_100hz_samples(
    client: TestClient, db_session: Session
) -> None:
    headers = _create_doctor_headers(db_session, "ready-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P1", count=512)

    status_info = check_window_readiness(db_session, "AUTO_P1")
    assert status_info["window_ready"] is True
    assert status_info["samples_count"] == 512
    assert 99.0 <= status_info["estimated_hz"] <= 101.0


def test_window_readiness_returns_not_ready_for_insufficient_samples(
    client: TestClient, db_session: Session
) -> None:
    headers = _create_doctor_headers(db_session, "short-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P2", count=100)

    status_info = check_window_readiness(db_session, "AUTO_P2")
    assert status_info["window_ready"] is False
    assert status_info["samples_count"] == 100
    assert "Insufficient sensor data" in status_info["reason"]


def test_automated_inference_runs_cnn_and_xgboost_and_persists_and_dedups(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    headers = _create_doctor_headers(db_session, "infer-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P3", count=512)
    _mock_models(monkeypatch, cnn_label=0, xgb_label=0)

    first = run_automated_inference(db_session, "AUTO_P3", force=False)
    assert first["window_ready"] is True
    assert first["skipped"] is False
    assert first["cnn_result"] is not None
    assert first["xgb_result"] is not None
    assert first["alerts_generated"] == []

    # Re-running with force=False and no new samples should deduplicate & skip.
    second = run_automated_inference(db_session, "AUTO_P3", force=False)
    assert second["skipped"] is True
    assert "No new sensor samples" in second["reason"]


def test_automated_inference_generates_alert_for_parkinsons_cnn_result(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    headers = _create_doctor_headers(db_session, "alert-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P4", count=512)
    _mock_models(monkeypatch, cnn_label=1, xgb_label=1)

    result = run_automated_inference(db_session, "AUTO_P4", force=True)
    assert len(result["alerts_generated"]) == 2
    levels = {a.alert_level.value for a in result["alerts_generated"]}
    assert "alert" in levels
    assert "warning" in levels


def test_inference_status_endpoint_returns_window_status(
    client: TestClient, db_session: Session
) -> None:
    headers = _create_doctor_headers(db_session, "status-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P5", count=512)

    res = client.get("/inference/status/AUTO_P5", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["patient_id"] == "AUTO_P5"
    assert body["window_ready"] is True
    assert body["samples_count"] == 512


def test_manual_trigger_runs_inference_for_assigned_doctor(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    headers = _create_doctor_headers(db_session, "trig-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P6", count=512)
    _mock_models(monkeypatch, cnn_label=1, xgb_label=0)

    res = client.post("/inference/trigger/AUTO_P6", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["window_ready"] is True
    assert body["skipped"] is False
    assert body["cnn_prediction_id"] is not None
    assert body["xgb_prediction_id"] is not None
    assert len(body["alerts_generated"]) == 1


def test_unassigned_doctor_cannot_trigger_inference(
    client: TestClient, db_session: Session
) -> None:
    owner_headers = _create_doctor_headers(db_session, "owner-doc@example.com")
    other_headers = _create_doctor_headers(db_session, "other-doc@example.com")
    _seed_patient_and_samples(client, owner_headers, db_session, "AUTO_P7", count=512)

    res = client.post("/inference/trigger/AUTO_P7", headers=other_headers)
    assert res.status_code == 403


def test_alerts_endpoint_and_acknowledge_alert(
    client: TestClient, db_session: Session, monkeypatch
) -> None:
    headers = _create_doctor_headers(db_session, "ack-doc@example.com")
    _seed_patient_and_samples(client, headers, db_session, "AUTO_P8", count=512)
    _mock_models(monkeypatch, cnn_label=1, xgb_label=0)

    trig = client.post("/inference/trigger/AUTO_P8", headers=headers)
    assert trig.status_code == 200

    list_res = client.get("/alerts/AUTO_P8", headers=headers)
    assert list_res.status_code == 200
    alerts = list_res.json()
    assert len(alerts) == 1
    alert_id = alerts[0]["id"]
    assert alerts[0]["acknowledged"] is False

    ack_res = client.post(f"/alerts/{alert_id}/acknowledge", headers=headers)
    assert ack_res.status_code == 200
    assert ack_res.json()["acknowledged"] is True

    unread_res = client.get("/alerts/AUTO_P8?acknowledged=false", headers=headers)
    assert unread_res.status_code == 200
    assert unread_res.json() == []

    # Patient can also view own alerts
    pat_headers = _create_patient_headers(
        db_session, "AUTO_P8", "auto-p8@example.com"
    )
    pat_res = client.get("/alerts/AUTO_P8", headers=pat_headers)
    assert pat_res.status_code == 200
    assert len(pat_res.json()) == 1
