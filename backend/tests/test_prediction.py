"""
Tests for the NeuroScreen CNN prediction service and API.

Covers:
- CNN model loading and inference
- Sensor input validation
- Prediction response validation
- Authentication
- Patient ownership and doctor assignment
- Prediction history access control

This is a research/screening prototype, not a clinically
validated diagnostic system.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import create_access_token
from app.database.database import SessionLocal
from app.services.auth_service import create_user, get_user_by_email
from app.services.prediction_service import (
    CHANNEL_NAMES,
    CLASSIFICATION_THRESHOLD,
    NUM_CHANNELS,
    WINDOW_SIZE,
    prediction_service,
)


# ============================================================
# TEST CLIENT AND CONSTANTS
# ============================================================

client = TestClient(app)

TEST_PATIENT_ID = "TEST-PREDICTION-001"
OTHER_PATIENT_ID = "TEST-PREDICTION-002"

DOCTOR_EMAIL = "prediction-tests@example.com"
OTHER_DOCTOR_EMAIL = "prediction-unassigned@example.com"


# ============================================================
# TEST DATA HELPERS
# ============================================================

def create_valid_sequence() -> np.ndarray:
    """Create a valid 512 x 6 sensor sequence."""

    return np.zeros(
        (WINDOW_SIZE, NUM_CHANNELS),
        dtype=np.float32,
    )


def get_or_create_user(email: str, role: str, patient_id: str | None = None):
    """Return an existing test user or create one."""

    with SessionLocal() as db:
        user = get_user_by_email(db, email)

        if user is None:
            user = create_user(
                db,
                email=email,
                password="PredictionTest123!",
                role=role,
                patient_id=patient_id,
            )

        user_id = user.id

    return user_id


def get_user_headers(email: str) -> dict[str, str]:
    """Create a JWT bearer header for an existing test user."""

    with SessionLocal() as db:
        user = get_user_by_email(db, email)

        assert user is not None, f"Test user {email} does not exist"

        token = create_access_token(subject=str(user.id))

    return {"Authorization": f"Bearer {token}"}


def ensure_test_doctor() -> dict[str, str]:
    """Create or reuse the primary test doctor."""

    get_or_create_user(
        email=DOCTOR_EMAIL,
        role="doctor",
    )

    return get_user_headers(DOCTOR_EMAIL)


def ensure_patient_record(patient_id: str) -> dict[str, str]:
    """
    Ensure a patient record exists and is assigned to the
    primary test doctor.

    Returns the doctor's bearer headers.
    """

    doctor_headers = ensure_test_doctor()

    response = client.post(
        "/api/patients",
        json={
            "patient_id": patient_id,
            "name": f"Prediction Test {patient_id}",
            "age": 25,
        },
        headers=doctor_headers,
    )

    assert response.status_code in (200, 201, 409), response.text

    return doctor_headers


def ensure_test_patient() -> dict[str, str]:
    """Ensure the primary test patient exists."""

    return ensure_patient_record(TEST_PATIENT_ID)


def ensure_patient_headers(patient_id: str) -> dict[str, str]:
    """Create or reuse a patient login linked to a patient record."""

    ensure_patient_record(patient_id)

    email = f"{patient_id.lower()}@prediction-tests.example.com"

    get_or_create_user(
        email=email,
        role="patient",
        patient_id=patient_id,
    )

    return get_user_headers(email)


def ensure_unassigned_doctor_headers() -> dict[str, str]:
    """Create a doctor who has no assignment to the test patient."""

    get_or_create_user(
        email=OTHER_DOCTOR_EMAIL,
        role="doctor",
    )

    return get_user_headers(OTHER_DOCTOR_EMAIL)


def prediction_payload(
    sequence: np.ndarray,
    patient_id: str = TEST_PATIENT_ID,
) -> dict:
    """Build a valid prediction API request payload."""

    return {
        "patient_id": patient_id,
        "sensor_data": sequence.tolist(),
    }


# ============================================================
# MODEL TESTS
# ============================================================

def test_prediction_model_loads():
    """CNN model should load successfully."""

    prediction_service.load_model()

    assert prediction_service.is_loaded is True
    assert prediction_service.model is not None


# ============================================================
# SERVICE TESTS
# ============================================================

def test_prediction_service_valid_sequence():
    """A valid 512 x 6 sequence should produce a prediction."""

    sequence = create_valid_sequence()

    result = prediction_service.predict(sequence)

    assert isinstance(result, dict)

    assert "probability" in result
    assert "predicted_label" in result
    assert "predicted_condition" in result
    assert "threshold" in result
    assert "window_size" in result
    assert "channels" in result
    assert "channel_names" in result


def test_prediction_probability_is_finite():
    """Prediction probability should be finite."""

    sequence = create_valid_sequence()

    result = prediction_service.predict(sequence)

    probability = result["probability"]

    assert np.isfinite(probability)
    assert 0.0 <= probability <= 1.0


# ============================================================
# INPUT VALIDATION TESTS
# ============================================================

def test_invalid_sequence_shape_rejected():
    """Sequences with an invalid shape should be rejected."""

    sequence = np.zeros(
        (256, 6),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="Invalid sensor sequence shape",
    ):
        prediction_service.predict(sequence)


def test_invalid_channel_count_rejected():
    """Sequences with an invalid number of channels should be rejected."""

    sequence = np.zeros(
        (512, 3),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="Invalid sensor sequence shape",
    ):
        prediction_service.predict(sequence)


def test_nan_values_rejected():
    """NaN sensor values should be rejected."""

    sequence = create_valid_sequence()
    sequence[0, 0] = np.nan

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        prediction_service.predict(sequence)


def test_infinite_values_rejected():
    """Infinite sensor values should be rejected."""

    sequence = create_valid_sequence()
    sequence[0, 0] = np.inf

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        prediction_service.predict(sequence)


# ============================================================
# STATUS ENDPOINT
# ============================================================

def test_prediction_status_endpoint():
    """Prediction status endpoint should remain public."""

    response = client.get("/prediction/status")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "NeuroScreen CNN Prediction"
    assert data["model_loaded"] is True
    assert data["window_size"] == WINDOW_SIZE
    assert data["channels"] == NUM_CHANNELS
    assert data["channel_names"] == CHANNEL_NAMES


# ============================================================
# AUTHENTICATION TESTS
# ============================================================

@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        (
            "post",
            "/prediction/predict",
            {
                "patient_id": TEST_PATIENT_ID,
                "sensor_data": np.zeros(
                    (WINDOW_SIZE, NUM_CHANNELS),
                    dtype=np.float32,
                ).tolist(),
            },
        ),
        (
            "post",
            f"/prediction/predict-from-sensors/{TEST_PATIENT_ID}",
            None,
        ),
        (
            "get",
            f"/prediction/results/{TEST_PATIENT_ID}",
            None,
        ),
    ],
)
def test_protected_prediction_endpoints_require_authentication(
    method,
    path,
    json_body,
):
    """Protected CNN endpoints should reject unauthenticated requests."""

    if method == "post" and json_body is not None:
        response = client.post(path, json=json_body)
    elif method == "post":
        response = client.post(path)
    else:
        response = client.get(path)

    assert response.status_code == 401


# ============================================================
# DIRECT PREDICTION ENDPOINT TESTS
# ============================================================

def test_prediction_endpoint_returns_expected_fields():
    """Prediction endpoint should return all expected response fields."""

    headers = ensure_test_patient()
    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    expected_fields = {
        "id",
        "patient_id",
        "probability",
        "predicted_label",
        "predicted_condition",
        "threshold",
        "window_size",
        "channels",
        "channel_names",
        "created_at",
    }

    assert expected_fields.issubset(data.keys())


def test_prediction_endpoint_probability_range():
    """Prediction endpoint probability should be between 0 and 1."""

    headers = ensure_test_patient()
    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 200, response.text

    probability = response.json()["probability"]

    assert 0.0 <= probability <= 1.0
    assert np.isfinite(probability)


def test_prediction_endpoint_threshold():
    """Prediction endpoint should use the selected threshold of 0.70."""

    headers = ensure_test_patient()
    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["threshold"] == pytest.approx(
        CLASSIFICATION_THRESHOLD
    )

    assert data["threshold"] == pytest.approx(0.70)


def test_prediction_label_matches_probability():
    """Predicted label should match the configured threshold."""

    headers = ensure_test_patient()
    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    probability = data["probability"]
    predicted_label = data["predicted_label"]
    threshold = data["threshold"]

    expected_label = int(probability >= threshold)

    assert predicted_label == expected_label


def test_prediction_condition_matches_label():
    """Predicted condition should correspond to the predicted label."""

    headers = ensure_test_patient()
    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    predicted_label = data["predicted_label"]
    predicted_condition = data["predicted_condition"]

    if predicted_label == 1:
        assert predicted_condition == "Parkinson's"
    else:
        assert predicted_label == 0
        assert predicted_condition == "Healthy"


# ============================================================
# CNN INPUT VALIDATION THROUGH API
# ============================================================

def test_prediction_endpoint_invalid_shape():
    """Prediction API should reject a sequence with the wrong shape."""

    headers = ensure_test_patient()

    sequence = np.zeros(
        (100, 6),
        dtype=np.float32,
    )

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 400


def test_prediction_endpoint_invalid_channel_count():
    """Prediction API should reject an incorrect number of channels."""

    headers = ensure_test_patient()

    sequence = np.zeros(
        (512, 3),
        dtype=np.float32,
    )

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert response.status_code == 400


# ============================================================
# PATIENT OWNERSHIP AND DOCTOR ASSIGNMENT TESTS
# ============================================================

def test_patient_can_predict_for_own_record():
    """A patient should be able to predict for their own record."""

    headers = ensure_patient_headers(TEST_PATIENT_ID)

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(
            create_valid_sequence(),
            TEST_PATIENT_ID,
        ),
        headers=headers,
    )

    assert response.status_code == 200, response.text


def test_patient_cannot_predict_for_another_patient():
    """A patient must not predict for another patient's record."""

    ensure_patient_record(OTHER_PATIENT_ID)
    headers = ensure_patient_headers(TEST_PATIENT_ID)

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(
            create_valid_sequence(),
            OTHER_PATIENT_ID,
        ),
        headers=headers,
    )

    assert response.status_code == 403


def test_unassigned_doctor_cannot_predict_for_patient():
    """A doctor without an assignment must not access the patient."""

    ensure_test_patient()
    headers = ensure_unassigned_doctor_headers()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(create_valid_sequence()),
        headers=headers,
    )

    assert response.status_code == 403


def test_assigned_doctor_can_predict_for_patient():
    """An assigned doctor should be able to predict for the patient."""

    headers = ensure_test_patient()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(create_valid_sequence()),
        headers=headers,
    )

    assert response.status_code == 200, response.text


# ============================================================
# SENSOR-TO-CNN ACCESS CONTROL
# ============================================================

def test_sensor_prediction_requires_patient_access():
    """A patient must not request CNN inference for another patient."""

    ensure_patient_record(OTHER_PATIENT_ID)
    headers = ensure_patient_headers(TEST_PATIENT_ID)

    response = client.post(
        f"/prediction/predict-from-sensors/{OTHER_PATIENT_ID}",
        headers=headers,
    )

    assert response.status_code == 403


def test_unassigned_doctor_cannot_request_sensor_prediction():
    """An unassigned doctor must not request sensor-based inference."""

    ensure_test_patient()
    headers = ensure_unassigned_doctor_headers()

    response = client.post(
        f"/prediction/predict-from-sensors/{TEST_PATIENT_ID}",
        headers=headers,
    )

    assert response.status_code == 403


# ============================================================
# PREDICTION RESULT HISTORY
# ============================================================

def test_prediction_results_endpoint_returns_patient_history():
    """Prediction history should return saved results for the patient."""

    headers = ensure_test_patient()

    sequence = create_valid_sequence()

    prediction_response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
        headers=headers,
    )

    assert prediction_response.status_code == 200, prediction_response.text

    response = client.get(
        f"/prediction/results/{TEST_PATIENT_ID}",
        headers=headers,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert isinstance(data, list)
    assert len(data) >= 1

    result = data[0]

    assert result["patient_id"] == TEST_PATIENT_ID
    assert "probability" in result
    assert "predicted_label" in result
    assert "predicted_condition" in result
    assert "threshold" in result
    assert "window_size" in result
    assert "channels" in result
    assert "created_at" in result


def test_patient_can_read_own_prediction_history():
    """A patient should be able to read their own prediction history."""

    doctor_headers = ensure_test_patient()

    client.post(
        "/prediction/predict",
        json=prediction_payload(create_valid_sequence()),
        headers=doctor_headers,
    )

    patient_headers = ensure_patient_headers(TEST_PATIENT_ID)

    response = client.get(
        f"/prediction/results/{TEST_PATIENT_ID}",
        headers=patient_headers,
    )

    assert response.status_code == 200, response.text


def test_patient_cannot_read_another_patients_prediction_history():
    """A patient must not read another patient's prediction history."""

    ensure_patient_record(OTHER_PATIENT_ID)
    patient_headers = ensure_patient_headers(TEST_PATIENT_ID)

    response = client.get(
        f"/prediction/results/{OTHER_PATIENT_ID}",
        headers=patient_headers,
    )

    assert response.status_code == 403


def test_unassigned_doctor_cannot_read_prediction_history():
    """An unassigned doctor must not read the patient's history."""

    ensure_test_patient()
    headers = ensure_unassigned_doctor_headers()

    response = client.get(
        f"/prediction/results/{TEST_PATIENT_ID}",
        headers=headers,
    )

    assert response.status_code == 403


def test_assigned_doctor_can_read_prediction_history():
    """An assigned doctor should be able to read prediction history."""

    headers = ensure_test_patient()

    response = client.get(
        f"/prediction/results/{TEST_PATIENT_ID}",
        headers=headers,
    )

    assert response.status_code == 200, response.text


# ============================================================
# UNKNOWN PATIENT TESTS
# ============================================================

def test_prediction_rejects_unknown_patient():
    """Direct prediction should reject an unknown patient."""

    headers = ensure_test_patient()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(
            create_valid_sequence(),
            "UNKNOWN-PREDICTION-PATIENT",
        ),
        headers=headers,
    )

    assert response.status_code == 404


def test_prediction_history_rejects_unknown_patient():
    """Prediction history should reject an unknown patient."""

    headers = ensure_test_patient()

    response = client.get(
        "/prediction/results/UNKNOWN-PREDICTION-PATIENT",
        headers=headers,
    )

    assert response.status_code == 404
