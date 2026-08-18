"""
Tests for the NeuroScreen CNN prediction service and API.

The prediction system:
    - accepts a 512 x 6 sensor sequence
    - normalizes the sequence using training statistics
    - runs the baseline 1D CNN
    - uses a classification threshold of 0.70
    - returns Healthy or Parkinson's
    - stores prediction results against a patient

This is a research/screening prototype and is not
a clinically validated diagnostic system.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.prediction_service import (
    CHANNEL_NAMES,
    CLASSIFICATION_THRESHOLD,
    NUM_CHANNELS,
    WINDOW_SIZE,
    prediction_service,
)


# ============================================================
# TEST CLIENT
# ============================================================

client = TestClient(app)

TEST_PATIENT_ID = "TEST-PREDICTION-001"


# ============================================================
# TEST DATA HELPERS
# ============================================================


def create_valid_sequence() -> np.ndarray:
    """
    Create a valid 512 x 6 sensor sequence.

    The values are finite floating-point values and
    match the expected CNN input shape.
    """

    return np.zeros(
        (WINDOW_SIZE, NUM_CHANNELS),
        dtype=np.float32,
    )


def ensure_test_patient() -> None:
    """
    Create the test patient if it does not already exist.

    The prediction API now requires a valid patient_id
    because prediction results are persisted in the database.
    """

    response = client.post(
        "/api/patients",
        json={
            "patient_id": TEST_PATIENT_ID,
            "name": "Prediction Test Patient",
            "age": 25,
        },
    )

    # 201/200 means the patient was created successfully.
    # 409 means it already exists.
    assert response.status_code in (200, 201, 409)


def prediction_payload(
    sequence: np.ndarray,
) -> dict:
    """
    Build a valid prediction API request payload.
    """

    return {
        "patient_id": TEST_PATIENT_ID,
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
    """
    NaN sensor values should be rejected.

    This test intentionally calls the prediction service directly
    rather than using TestClient because JSON does not support NaN.
    """

    sequence = create_valid_sequence()

    sequence[0, 0] = np.nan

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        prediction_service.predict(sequence)


def test_infinite_values_rejected():
    """
    Infinite sensor values should be rejected.

    This test intentionally calls the prediction service directly
    rather than using TestClient because JSON does not support
    Infinity values.
    """

    sequence = create_valid_sequence()

    sequence[0, 0] = np.inf

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        prediction_service.predict(sequence)


# ============================================================
# STATUS ENDPOINT TEST
# ============================================================


def test_prediction_status_endpoint():
    """Prediction status endpoint should report the CNN service state."""

    response = client.get(
        "/prediction/status"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "NeuroScreen CNN Prediction"
    assert data["model_loaded"] is True
    assert data["window_size"] == WINDOW_SIZE
    assert data["channels"] == NUM_CHANNELS
    assert data["channel_names"] == CHANNEL_NAMES


# ============================================================
# PREDICTION ENDPOINT TESTS
# ============================================================


def test_prediction_endpoint_returns_expected_fields():
    """
    Prediction endpoint should return all expected response fields.
    """

    ensure_test_patient()

    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 200

    data = response.json()

    expected_fields = {
        "probability",
        "predicted_label",
        "predicted_condition",
        "threshold",
        "window_size",
        "channels",
        "channel_names",
    }

    assert expected_fields.issubset(data.keys())


def test_prediction_endpoint_probability_range():
    """Prediction endpoint probability should be between 0 and 1."""

    ensure_test_patient()

    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 200

    probability = response.json()["probability"]

    assert 0.0 <= probability <= 1.0
    assert np.isfinite(probability)


def test_prediction_endpoint_threshold():
    """Prediction endpoint should use the selected threshold of 0.70."""

    ensure_test_patient()

    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["threshold"] == pytest.approx(
        CLASSIFICATION_THRESHOLD
    )

    assert data["threshold"] == pytest.approx(0.70)


def test_prediction_label_matches_probability():
    """
    Predicted label should match the configured threshold.

    label 1 -> probability >= 0.70
    label 0 -> probability < 0.70
    """

    ensure_test_patient()

    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 200

    data = response.json()

    probability = data["probability"]
    predicted_label = data["predicted_label"]
    threshold = data["threshold"]

    expected_label = int(
        probability >= threshold
    )

    assert predicted_label == expected_label


def test_prediction_condition_matches_label():
    """
    Predicted condition should correspond to the predicted label.

    0 -> Healthy
    1 -> Parkinson's
    """

    ensure_test_patient()

    sequence = create_valid_sequence()

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 200

    data = response.json()

    predicted_label = data["predicted_label"]
    predicted_condition = data["predicted_condition"]

    if predicted_label == 1:
        assert predicted_condition == "Parkinson's"

    else:
        assert predicted_label == 0
        assert predicted_condition == "Healthy"


# ============================================================
# ADDITIONAL API VALIDATION
# ============================================================


def test_prediction_endpoint_invalid_shape():
    """
    Prediction API should reject a sequence with the wrong shape.
    """

    ensure_test_patient()

    sequence = np.zeros(
        (100, 6),
        dtype=np.float32,
    )

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 400


def test_prediction_endpoint_invalid_channel_count():
    """
    Prediction API should reject a sequence with the wrong
    number of sensor channels.
    """

    ensure_test_patient()

    sequence = np.zeros(
        (512, 3),
        dtype=np.float32,
    )

    response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert response.status_code == 400


# ============================================================
# PREDICTION RESULT HISTORY
# ============================================================


def test_prediction_results_endpoint_returns_patient_history():
    """
    Prediction results endpoint should return saved predictions
    for the requested patient.
    """

    ensure_test_patient()

    sequence = create_valid_sequence()

    prediction_response = client.post(
        "/prediction/predict",
        json=prediction_payload(sequence),
    )

    assert prediction_response.status_code == 200

    response = client.get(
        f"/prediction/results/{TEST_PATIENT_ID}"
    )

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data, list)
    assert len(data) >= 1

    result = data[-1]

    assert result["patient_id"] == TEST_PATIENT_ID
    assert "probability" in result
    assert "predicted_label" in result
    assert "predicted_condition" in result
    assert "threshold" in result
    assert "window_size" in result
    assert "channels" in result
    assert "created_at" in result