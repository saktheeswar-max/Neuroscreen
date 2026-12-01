"""Tests for NeuroSense Personal Neurological Baseline Engine."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token
from app.database.models import PersonalBaseline, SensorData
from app.services.auth_service import create_user
from app.services.personal_baseline_service import evaluate_personal_baseline
from app.services.signal_quality_service import compute_signal_quality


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
        json={"patient_id": patient_id, "name": f"Patient {patient_id}", "age": 60},
        headers=doc_headers,
    )
    assert res.status_code == 201


def _make_window(
    patient_id: str,
    *,
    amp: float = 0.05,
    freq_hz: float = 1.5,
    activity_mode: str = "resting",
    count: int = 512,
    day_offset: int = 0,
) -> list[SensorData]:
    base = datetime(2026, 3, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=day_offset)
    return [
        SensorData(
            patient_id=patient_id,
            timestamp=base + timedelta(milliseconds=10 * i),
            heart_rate=72.0,
            spo2=98.0,
            accel_x=amp * math.sin(2 * math.pi * freq_hz * (i / 100.0)),
            accel_y=amp * math.cos(2 * math.pi * freq_hz * (i / 100.0)),
            accel_z=9.81 + 0.02 * math.sin(2 * math.pi * freq_hz * (i / 100.0)),
            gyro_x=amp * 1.5 * math.sin(2 * math.pi * freq_hz * (i / 100.0)),
            gyro_y=amp * 1.2 * math.cos(2 * math.pi * freq_hz * (i / 100.0)),
            gyro_z=0.02 * math.sin(2 * math.pi * freq_hz * (i / 100.0)),
            activity_mode=activity_mode,
        )
        for i in range(count)
    ]


def test_personal_baseline_calibration_sqi_gate_and_persistent_deviation(
    client: TestClient, db_session: Session
) -> None:
    doc_headers = _doctor_headers(db_session, "base-doc@example.com")
    _create_patient(client, doc_headers, "BASE_P1")

    # 1. Low-SQI / incomplete window must be skipped
    short_win = _make_window("BASE_P1", count=100)
    short_sqi = compute_signal_quality(short_win)
    skipped = evaluate_personal_baseline(db_session, "BASE_P1", short_win, short_sqi)
    assert skipped["evaluated"] is False

    # 2. Calibrate over 5 clean resting windows
    for idx in range(5):
        clean_win = _make_window("BASE_P1", amp=0.05 + idx * 0.002, freq_hz=1.5, day_offset=idx)
        sqi = compute_signal_quality(clean_win)
        assert sqi["score"] >= 80
        res = evaluate_personal_baseline(db_session, "BASE_P1", clean_win, sqi)
        assert res["evaluated"] is True
        assert res["baseline_locked"] is (idx == 4)

    baseline = (
        db_session.query(PersonalBaseline)
        .filter_by(patient_id="BASE_P1", activity_mode="resting")
        .first()
    )
    assert baseline is not None
    assert baseline.baseline_locked is True
    locked_accel_med = baseline.feature_medians["accel_rms"]

    # 3. Inject strong 5 Hz tremor across 3 consecutive sessions ->
    #    baseline must NOT adapt, and alert fires only on 3rd consecutive anomaly.
    for day in range(5, 8):
        tremor_win = _make_window("BASE_P1", amp=0.80, freq_hz=5.0, day_offset=day)
        sqi = compute_signal_quality(tremor_win)
        out = evaluate_personal_baseline(db_session, "BASE_P1", tremor_win, sqi)
        assert out["deviation_score"] >= 2.5
        assert out["persistent_alert_triggered"] is (day == 7)

    db_session.refresh(baseline)
    # Controlled adaptation: baseline median did not drift toward tremor
    assert baseline.feature_medians["accel_rms"] == locked_accel_med

    alerts = client.get("/alerts/BASE_P1", headers=doc_headers).json()
    assert len(alerts) == 1
    assert "NeuroSense Personal Baseline Alert" in alerts[0]["message"]


def test_baseline_api_and_reset_permissions(
    client: TestClient, db_session: Session
) -> None:
    owner_headers = _doctor_headers(db_session, "base-owner@example.com")
    other_headers = _doctor_headers(db_session, "base-other@example.com")
    _create_patient(client, owner_headers, "BASE_P2")

    win = _make_window("BASE_P2", activity_mode="walking")
    evaluate_personal_baseline(db_session, "BASE_P2", win, compute_signal_quality(win))

    get_res = client.get("/baseline/BASE_P2", headers=owner_headers)
    assert get_res.status_code == 200
    body = get_res.json()
    assert len(body["profiles"]) == 1
    assert body["profiles"][0]["activity_mode"] == "walking"

    assert client.get("/baseline/BASE_P2", headers=other_headers).status_code == 403

    reset_res = client.post("/baseline/BASE_P2/reset", headers=owner_headers)
    assert reset_res.status_code == 200
    assert reset_res.json()["reset_profiles"] == 1
    assert client.get("/baseline/BASE_P2", headers=owner_headers).json()["profiles"] == []
