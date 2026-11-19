"""API tests for the six-class XGBoost prediction endpoints."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

import app.api.multiclass_prediction as multiclass_api
from app.core.security import create_access_token
from app.database.auth_models import DoctorPatientAssignment
from app.database.models import (
    MulticlassPredictionResult,
    Patient,
)
from app.services.auth_service import create_user


CLASS_PROBABILITIES = {
    "Healthy": 0.10,
    "Parkinson's": 0.50,
    "Essential Tremor": 0.10,
    "Atypical Parkinsonism": 0.10,
    "Multiple Sclerosis": 0.10,
    "Other Movement Disorders": 0.10,
}


def make_prediction() -> dict:
    """Return deterministic inference output for API tests."""
    return {
        "predicted_label": 1,
        "predicted_condition": "Parkinson's",
        "class_probabilities": CLASS_PROBABILITIES.copy(),
        "window_size": 512,
        "channels": 6,
        "channel_names": [
            "acc_x",
            "acc_y",
            "acc_z",
            "gyro_x",
            "gyro_y",
            "gyro_z",
        ],
        "feature_count": 96,
        "sampling_rate_hz": 100,
        "window_duration_seconds": 5.12,
        "model_name": "Test XGBoost Model",
        "model_version": "1.0.0",
        "probabilities_calibrated": False,
        "research_only": True,
        "diagnostic_disclaimer": (
            "Research prototype only. This prediction is not a clinical diagnosis."
        ),
    }


def create_doctor_headers(
    db_session: Session,
    email: str = "xgboost-doctor@example.com",
) -> dict[str, str]:
    """Create a doctor account and return its bearer token."""
    doctor = create_user(
        db=db_session,
        email=email,
        password="TestDoctorPassword123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doctor.id))
    return {"Authorization": f"Bearer {token}"}


def create_patient_headers(
    db_session: Session,
    patient_id: str,
) -> dict[str, str]:
    """Create a patient account linked to an existing patient record."""
    patient_user = create_user(
        db=db_session,
        email=f"{patient_id.lower()}@xgboost-test.example.com",
        password="TestPatientPassword123!",
        role="patient",
        patient_id=patient_id,
    )
    token = create_access_token(subject=str(patient_user.id))
    return {"Authorization": f"Bearer {token}"}


def create_patient_record(
    client,
    doctor_headers: dict[str, str],
    patient_id: str,
) -> None:
    """Create a patient through the secured API and assign the doctor."""
    response = client.post(
        "/api/patients",
        json={
            "patient_id": patient_id,
            "name": f"Patient {patient_id}",
            "age": 60,
        },
        headers=doctor_headers,
    )
    assert response.status_code == 201, response.text


def create_patient(
    db_session: Session,
    patient_id: str = "API-P001",
) -> Patient:
    """Insert a patient directly for tests that need only a DB record."""
    patient = Patient(
        patient_id=patient_id,
        name="API Test Patient",
        age=60,
    )
    db_session.add(patient)
    db_session.flush()
    return patient


def install_fake_prediction(monkeypatch) -> None:
    """Replace model inference with deterministic test output."""
    monkeypatch.setattr(
        multiclass_api.xgboost_prediction_service,
        "predict",
        lambda sensor_data: make_prediction(),
    )


def make_sensor_window() -> list[list[float]]:
    return [
        [float(index), 0.1, 9.8, 0.01, 0.02, 0.03]
        for index in range(512)
    ]


def test_xgboost_status_endpoint_is_public(client):
    response = client.get("/prediction/xgboost/status")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "NeuroScreen Multiclass XGBoost Prediction"
    assert data["window_size"] == 512
    assert data["channels"] == 6
    assert data["classes"] == 6
    assert data["feature_count"] == 96
    assert data["sampling_rate_hz"] == 100
    assert data["probabilities_calibrated"] is False
    assert data["research_only"] is True
    assert data["channel_names"] == [
        "acc_x",
        "acc_y",
        "acc_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
    ]


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        (
            "post",
            "/prediction/xgboost/predict",
            {
                "patient_id": "API-P001",
                "sensor_data": make_sensor_window(),
            },
        ),
        (
            "post",
            "/prediction/xgboost/predict-from-sensors/API-P001",
            None,
        ),
        (
            "get",
            "/prediction/xgboost/results/API-P001",
            None,
        ),
    ],
)
def test_protected_endpoints_require_authentication(
    client,
    method,
    path,
    json_body,
):
    if method == "post":
        response = client.post(path, json=json_body)
    else:
        response = client.get(path)

    assert response.status_code == 401


def test_direct_prediction_succeeds_and_persists_result(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")
    install_fake_prediction(monkeypatch)

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "API-P001",
            "sensor_data": make_sensor_window(),
        },
        headers=doctor_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["patient_id"] == "API-P001"
    assert data["predicted_label"] == 1
    assert data["predicted_condition"] == "Parkinson's"
    assert data["model_name"] == "Test XGBoost Model"
    assert data["model_version"] == "1.0.0"
    assert data["window_size"] == 512
    assert data["channels"] == 6
    assert data["sample_rate"] == 100
    assert data["feature_count"] == 96
    assert data["channel_names"] == [
        "acc_x",
        "acc_y",
        "acc_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
    ]
    assert data["window_duration_seconds"] == 5.12
    assert data["probabilities_calibrated"] is False
    assert data["research_only"] is True
    assert "not a clinical diagnosis" in data["diagnostic_disclaimer"]

    probabilities = data["class_probabilities"]
    assert len(probabilities) == 6
    assert sum(probabilities.values()) == pytest.approx(1.0)

    saved = (
        db_session.query(MulticlassPredictionResult)
        .filter(
            MulticlassPredictionResult.patient_id == "API-P001"
        )
        .all()
    )

    assert len(saved) == 1
    assert saved[0].predicted_label == 1
    assert saved[0].predicted_condition == "Parkinson's"
    assert saved[0].sample_rate == 100
    assert saved[0].research_only is True


def test_direct_prediction_rejects_invalid_window(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")

    def reject_window(sensor_data):
        raise ValueError("Expected sensor window shape (512, 6)")

    monkeypatch.setattr(
        multiclass_api.xgboost_prediction_service,
        "predict",
        reject_window,
    )

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "API-P001",
            "sensor_data": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        },
        headers=doctor_headers,
    )

    assert response.status_code == 400
    assert "512" in response.json()["detail"]


def test_direct_prediction_rejects_unknown_patient(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)

    def prediction_must_not_run(sensor_data):
        pytest.fail("Inference must not run for an unknown patient")

    monkeypatch.setattr(
        multiclass_api.xgboost_prediction_service,
        "predict",
        prediction_must_not_run,
    )

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "UNKNOWN-PATIENT",
            "sensor_data": make_sensor_window(),
        },
        headers=doctor_headers,
    )

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_patient_can_predict_for_own_record(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-PATIENT-OWN")

    patient_headers = create_patient_headers(
        db_session,
        "API-PATIENT-OWN",
    )
    install_fake_prediction(monkeypatch)

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "API-PATIENT-OWN",
            "sensor_data": make_sensor_window(),
        },
        headers=patient_headers,
    )

    assert response.status_code == 200
    assert response.json()["patient_id"] == "API-PATIENT-OWN"


def test_patient_cannot_predict_for_another_patient(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-PATIENT-OWN")
    create_patient_record(client, doctor_headers, "API-PATIENT-OTHER")

    patient_headers = create_patient_headers(
        db_session,
        "API-PATIENT-OWN",
    )

    def prediction_must_not_run(sensor_data):
        pytest.fail("Inference must not run for an unauthorized patient")

    monkeypatch.setattr(
        multiclass_api.xgboost_prediction_service,
        "predict",
        prediction_must_not_run,
    )

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "API-PATIENT-OTHER",
            "sensor_data": make_sensor_window(),
        },
        headers=patient_headers,
    )

    assert response.status_code == 403


def test_unassigned_doctor_cannot_predict_for_patient(
    client,
    db_session,
    monkeypatch,
):
    assigned_doctor_headers = create_doctor_headers(
        db_session,
        "assigned-xgboost-doctor@example.com",
    )
    create_patient_record(
        client,
        assigned_doctor_headers,
        "API-PATIENT-ASSIGNED",
    )

    unassigned_doctor_headers = create_doctor_headers(
        db_session,
        "unassigned-xgboost-doctor@example.com",
    )

    def prediction_must_not_run(sensor_data):
        pytest.fail("Inference must not run for an unassigned doctor")

    monkeypatch.setattr(
        multiclass_api.xgboost_prediction_service,
        "predict",
        prediction_must_not_run,
    )

    response = client.post(
        "/prediction/xgboost/predict",
        json={
            "patient_id": "API-PATIENT-ASSIGNED",
            "sensor_data": make_sensor_window(),
        },
        headers=unassigned_doctor_headers,
    )

    assert response.status_code == 403


def test_prediction_from_stored_sensors_succeeds(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")
    install_fake_prediction(monkeypatch)

    expected_window = [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        for _ in range(512)
    ]

    def fake_latest_window(
        db,
        patient_id,
        *,
        window_size,
        sample_rate,
        interval_tolerance=0.20,
    ):
        assert patient_id == "API-P001"
        assert window_size == 512
        assert sample_rate == 100.0
        return expected_window

    monkeypatch.setattr(
        multiclass_api,
        "get_latest_sensor_window",
        fake_latest_window,
    )

    response = client.post(
        "/prediction/xgboost/predict-from-sensors/API-P001",
        headers=doctor_headers,
    )

    assert response.status_code == 200
    assert response.json()["patient_id"] == "API-P001"
    assert response.json()["predicted_condition"] == "Parkinson's"


def test_prediction_from_stored_sensors_rejects_insufficient_samples(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")

    def insufficient_window(*args, **kwargs):
        raise ValueError(
            "Expected 512 sensor records, found only 100"
        )

    monkeypatch.setattr(
        multiclass_api,
        "get_latest_sensor_window",
        insufficient_window,
    )

    response = client.post(
        "/prediction/xgboost/predict-from-sensors/API-P001",
        headers=doctor_headers,
    )

    assert response.status_code == 400
    assert "512" in response.json()["detail"]


def test_prediction_from_stored_sensors_rejects_unknown_patient(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)

    def window_must_not_run(*args, **kwargs):
        pytest.fail(
            "Sensor window retrieval must not run for unknown patient"
        )

    monkeypatch.setattr(
        multiclass_api,
        "get_latest_sensor_window",
        window_must_not_run,
    )

    response = client.post(
        "/prediction/xgboost/predict-from-sensors/UNKNOWN-PATIENT",
        headers=doctor_headers,
    )

    assert response.status_code == 404


def test_patient_cannot_read_another_patients_sensor_prediction(
    client,
    db_session,
    monkeypatch,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-PATIENT-OWN")
    create_patient_record(client, doctor_headers, "API-PATIENT-OTHER")

    patient_headers = create_patient_headers(
        db_session,
        "API-PATIENT-OWN",
    )

    def window_must_not_run(*args, **kwargs):
        pytest.fail(
            "Sensor window retrieval must not run for unauthorized patient"
        )

    monkeypatch.setattr(
        multiclass_api,
        "get_latest_sensor_window",
        window_must_not_run,
    )

    response = client.post(
        "/prediction/xgboost/predict-from-sensors/API-PATIENT-OTHER",
        headers=patient_headers,
    )

    assert response.status_code == 403


def test_prediction_history_returns_saved_results(
    client,
    db_session,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")

    result = MulticlassPredictionResult(
        patient_id="API-P001",
        predicted_label=1,
        predicted_condition="Parkinson's",
        class_probabilities=CLASS_PROBABILITIES.copy(),
        model_name="Test XGBoost Model",
        model_version="1.0.0",
        window_size=512,
        channels=6,
        sample_rate=100.0,
        probabilities_calibrated=False,
        research_only=True,
    )

    db_session.add(result)
    db_session.flush()

    response = client.get(
        "/prediction/xgboost/results/API-P001",
        headers=doctor_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["patient_id"] == "API-P001"
    assert data[0]["predicted_label"] == 1
    assert data[0]["predicted_condition"] == "Parkinson's"
    assert data[0]["class_probabilities"] == CLASS_PROBABILITIES
    assert data[0]["model_version"] == "1.0.0"


def test_patient_can_read_own_prediction_history(
    client,
    db_session,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-PATIENT-OWN")

    patient_headers = create_patient_headers(
        db_session,
        "API-PATIENT-OWN",
    )

    result = MulticlassPredictionResult(
        patient_id="API-PATIENT-OWN",
        predicted_label=1,
        predicted_condition="Parkinson's",
        class_probabilities=CLASS_PROBABILITIES.copy(),
        model_name="Test XGBoost Model",
        model_version="1.0.0",
        window_size=512,
        channels=6,
        sample_rate=100.0,
        probabilities_calibrated=False,
        research_only=True,
    )
    db_session.add(result)
    db_session.flush()

    response = client.get(
        "/prediction/xgboost/results/API-PATIENT-OWN",
        headers=patient_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["patient_id"] == "API-PATIENT-OWN"


def test_patient_cannot_read_another_patients_prediction_history(
    client,
    db_session,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-PATIENT-OWN")
    create_patient_record(client, doctor_headers, "API-PATIENT-OTHER")

    patient_headers = create_patient_headers(
        db_session,
        "API-PATIENT-OWN",
    )

    response = client.get(
        "/prediction/xgboost/results/API-PATIENT-OTHER",
        headers=patient_headers,
    )

    assert response.status_code == 403


def test_unassigned_doctor_cannot_read_prediction_history(
    client,
    db_session,
):
    assigned_doctor_headers = create_doctor_headers(
        db_session,
        "history-assigned-doctor@example.com",
    )
    create_patient_record(
        client,
        assigned_doctor_headers,
        "API-PATIENT-HISTORY",
    )

    unassigned_doctor_headers = create_doctor_headers(
        db_session,
        "history-unassigned-doctor@example.com",
    )

    response = client.get(
        "/prediction/xgboost/results/API-PATIENT-HISTORY",
        headers=unassigned_doctor_headers,
    )

    assert response.status_code == 403


def test_prediction_history_rejects_unknown_patient(
    client,
    db_session,
):
    doctor_headers = create_doctor_headers(db_session)

    response = client.get(
        "/prediction/xgboost/results/UNKNOWN-PATIENT",
        headers=doctor_headers,
    )

    assert response.status_code == 404


def test_prediction_history_rejects_invalid_date_range(
    client,
    db_session,
):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "API-P001")

    response = client.get(
        "/prediction/xgboost/results/API-P001",
        params={
            "start_time": "2026-11-15T12:00:00+00:00",
            "end_time": "2026-11-15T10:00:00+00:00",
        },
        headers=doctor_headers,
    )

    assert response.status_code == 400
    assert "start_time" in response.json()["detail"]

