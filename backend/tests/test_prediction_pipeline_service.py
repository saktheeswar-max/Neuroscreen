"""Regression tests for the DB-to-CNN pipeline and prediction history."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy.orm import Session

import app.services.prediction_pipeline_service as pipeline_module
from app.core.security import create_access_token
from app.database.models import Patient, PredictionResult, SensorData
from app.services.auth_service import create_user
from app.services.prediction_pipeline_service import (
    InsufficientSensorDataError,
    predict_from_sensor_data,
)
from app.services.prediction_result_service import get_prediction_results


def _create_doctor_headers(
    db_session: Session,
    email: str = "pipeline-doctor@example.com",
) -> dict[str, str]:
    doctor = create_user(
        db_session,
        email=email,
        password="PipelineDoctor123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doctor.id))
    return {"Authorization": f"Bearer {token}"}


def _create_patient(client, headers: dict[str, str], patient_id: str) -> None:
    response = client.post(
        "/api/patients",
        json={"patient_id": patient_id, "name": f"Patient {patient_id}", "age": 55},
        headers=headers,
    )
    assert response.status_code == 201, response.text


def _add_100hz_sensor_records(
    db_session: Session,
    patient_id: str,
    count: int,
    *,
    start_time: datetime | None = None,
) -> None:
    if start_time is None:
        start_time = datetime(2026, 8, 16, 12, 0, 0, tzinfo=timezone.utc)

    records = [
        SensorData(
            patient_id=patient_id,
            timestamp=start_time + timedelta(seconds=index * 0.01),
            heart_rate=72.0,
            spo2=98.0,
            accel_x=float(index),
            accel_y=float(index + 1000),
            accel_z=float(index + 2000),
            gyro_x=float(index + 3000),
            gyro_y=float(index + 4000),
            gyro_z=float(index + 5000),
        )
        for index in range(count)
    ]
    db_session.add_all(records)
    db_session.flush()


def test_cnn_pipeline_uses_latest_512_samples_in_chronological_order(
    client,
    db_session: Session,
    monkeypatch,
) -> None:
    """When >512 samples exist, DB CNN inference must use the newest 512."""
    doctor_headers = _create_doctor_headers(db_session)
    patient_id = "PIPE-LATEST-001"
    _create_patient(client, doctor_headers, patient_id)
    _add_100hz_sensor_records(db_session, patient_id, 600)

    captured: dict[str, np.ndarray] = {}

    def fake_predict(sequence: np.ndarray) -> dict:
        captured["sequence"] = np.asarray(sequence, dtype=np.float32)
        return {
            "probability": 0.25,
            "predicted_label": 0,
            "predicted_condition": "Healthy",
            "threshold": 0.70,
            "window_size": 512,
            "channels": 6,
            "channel_names": [
                "Accelerometer_X",
                "Accelerometer_Y",
                "Accelerometer_Z",
                "Gyroscope_X",
                "Gyroscope_Y",
                "Gyroscope_Z",
            ],
        }

    monkeypatch.setattr(pipeline_module.prediction_service, "predict", fake_predict)

    result = predict_from_sensor_data(db_session, patient_id)

    assert result["samples_used"] == 512
    sequence = captured["sequence"]
    assert sequence.shape == (512, 6)
    assert sequence.dtype == np.float32
    # Newest 512 out of 600 samples are indices 88..599 in chronological order.
    np.testing.assert_allclose(sequence[:, 0], np.arange(88, 600, dtype=np.float32))
    np.testing.assert_allclose(sequence[0], [88.0, 1088.0, 2088.0, 3088.0, 4088.0, 5088.0])
    np.testing.assert_allclose(sequence[-1], [599.0, 1599.0, 2599.0, 3599.0, 4599.0, 5599.0])


def test_cnn_pipeline_rejects_insufficient_samples(
    client,
    db_session: Session,
) -> None:
    """Fewer than 512 samples must raise InsufficientSensorDataError and HTTP 400."""
    doctor_headers = _create_doctor_headers(db_session, "pipe-insuff@example.com")
    patient_id = "PIPE-INSUFF-001"
    _create_patient(client, doctor_headers, patient_id)
    _add_100hz_sensor_records(db_session, patient_id, 100)

    with pytest.raises(InsufficientSensorDataError):
        predict_from_sensor_data(db_session, patient_id)

    response = client.post(
        f"/prediction/predict-from-sensors/{patient_id}",
        headers=doctor_headers,
    )
    assert response.status_code == 400
    assert "512" in response.json()["detail"]


def test_cnn_pipeline_rejects_irregular_sampling_intervals(
    client,
    db_session: Session,
) -> None:
    """Irregular sampling intervals (e.g. 1 Hz instead of 100 Hz) must return HTTP 400."""
    doctor_headers = _create_doctor_headers(db_session, "pipe-irreg@example.com")
    patient_id = "PIPE-IRREG-001"
    _create_patient(client, doctor_headers, patient_id)

    start_time = datetime(2026, 8, 16, 12, 0, 0, tzinfo=timezone.utc)
    records = [
        SensorData(
            patient_id=patient_id,
            timestamp=start_time + timedelta(seconds=float(index)),
            heart_rate=72.0,
            spo2=98.0,
            accel_x=0.1,
            accel_y=0.2,
            accel_z=9.8,
            gyro_x=0.01,
            gyro_y=0.02,
            gyro_z=0.03,
        )
        for index in range(512)
    ]
    db_session.add_all(records)
    db_session.flush()

    response = client.post(
        f"/prediction/predict-from-sensors/{patient_id}",
        headers=doctor_headers,
    )
    assert response.status_code == 400
    assert "sampling" in response.json()["detail"].lower()


def test_cnn_history_rejects_invalid_date_range_and_orders_newest_first(
    client,
    db_session: Session,
) -> None:
    """CNN prediction history must reject start_time > end_time and sort deterministically."""
    doctor_headers = _create_doctor_headers(db_session, "pipe-history@example.com")
    patient_id = "PIPE-HIST-001"
    _create_patient(client, doctor_headers, patient_id)

    same_time = datetime(2026, 8, 16, 12, 0, 0, tzinfo=timezone.utc)
    first = PredictionResult(
        patient_id=patient_id,
        probability=0.15,
        predicted_label=0,
        predicted_condition="Healthy",
        threshold=0.70,
        window_size=512,
        channels=6,
        created_at=same_time,
    )
    second = PredictionResult(
        patient_id=patient_id,
        probability=0.85,
        predicted_label=1,
        predicted_condition="Parkinson's",
        threshold=0.70,
        window_size=512,
        channels=6,
        created_at=same_time,
    )
    db_session.add_all([first, second])
    db_session.flush()

    results = get_prediction_results(db_session, patient_id=patient_id)
    assert [r.id for r in results] == [second.id, first.id]

    bad_range_response = client.get(
        f"/prediction/results/{patient_id}",
        params={
            "start_time": "2026-08-16T14:00:00+00:00",
            "end_time": "2026-08-16T12:00:00+00:00",
        },
        headers=doctor_headers,
    )
    assert bad_range_response.status_code == 400
    assert "start_time" in bad_range_response.json()["detail"]


def test_cnn_normalization_matches_training_statistics() -> None:
    """CNN service normalization stats and channel order must match training CSV."""
    from pathlib import Path
    import pandas as pd
    from app.services.prediction_service import (
        CHANNEL_NAMES,
        NORMALIZATION_MEAN,
        NORMALIZATION_STD,
        PredictionService,
    )

    stats_path = (
        Path(__file__).resolve().parents[2]
        / "ai"
        / "datasets"
        / "sequences"
        / "pads"
        / "normalization_statistics.csv"
    )
    if not stats_path.is_file():
        pytest.skip("PADS normalization_statistics.csv is unavailable.")

    stats_df = pd.read_csv(stats_path)
    assert stats_df["channel"].tolist() == CHANNEL_NAMES
    np.testing.assert_allclose(
        NORMALIZATION_MEAN,
        stats_df["mean"].to_numpy(dtype=np.float32),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        NORMALIZATION_STD,
        stats_df["std"].to_numpy(dtype=np.float32),
        rtol=1e-6,
        atol=1e-8,
    )

    raw = np.ones((512, 6), dtype=np.float32)
    normalized = PredictionService.normalize_sequence(raw)
    expected = (raw - NORMALIZATION_MEAN) / NORMALIZATION_STD
    np.testing.assert_allclose(normalized, expected, rtol=1e-6, atol=1e-8)


def test_cnn_service_rejects_non_finite_model_output(monkeypatch) -> None:
    """Non-finite raw CNN model predictions must raise rather than clipping NaN."""
    from app.services.prediction_service import PredictionService

    svc = PredictionService()

    class _NaNModel:
        def predict(self, batch, verbose=0):
            return np.array([[np.nan]], dtype=np.float32)

    svc.model = _NaNModel()
    with pytest.raises(RuntimeError, match="non-finite"):
        svc.predict(np.zeros((512, 6), dtype=np.float32))


def test_cnn_sensor_endpoint_persists_prediction_from_latest_window(
    client,
    db_session: Session,
) -> None:
    """End-to-end POST /prediction/predict-from-sensors/{patient_id} persists result."""
    doctor_headers = _create_doctor_headers(db_session, "pipe-e2e@example.com")
    patient_id = "PIPE-E2E-001"
    _create_patient(client, doctor_headers, patient_id)
    _add_100hz_sensor_records(db_session, patient_id, 600)

    response = client.post(
        f"/prediction/predict-from-sensors/{patient_id}",
        headers=doctor_headers,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["patient_id"] == patient_id
    assert payload["samples_used"] == 512
    assert payload["window_size"] == 512
    assert payload["channels"] == 6
    assert 0.0 <= payload["probability"] <= 1.0

    history = client.get(
        f"/prediction/results/{patient_id}",
        headers=doctor_headers,
    )
    assert history.status_code == 200
    items = history.json()
    assert len(items) == 1
    assert items[0]["id"] == payload["id"]
